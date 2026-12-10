"""
yield_core.py - engine for the Crop Yield Prediction app (no Streamlit code here).

Pipeline
  1. detect columns -> clean -> drop unusable features
  2. label-free feature engineering (ratios, ranges, SAR cross-pol, NDVI x rain, cluster anomalies)
     + optional previous-year yield features (time-aware, no look-ahead)
  3. gap filling: several imputers are tested by hiding known values; the best one is used
  4. correlation report (Pearson, Spearman, within-cluster, mutual information)
  5. many models, validated via LOYO / GroupKFold / KFold; ensemble weighted by out-of-fold RMSE
  6. ground evidence (news / uploaded reports / CCE) -> adjustment of the model yield
"""
from __future__ import annotations

import difflib
import io
import re
import warnings
from email.utils import parsedate_to_datetime
from html import unescape

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.feature_selection import mutual_info_regression
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge, ElasticNet, Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

warnings.filterwarnings("ignore")

# =============================================================================
# 1. Column detection / cleaning
# =============================================================================
LEVEL_KEYS = {
    "circle": ["circle", "revenue_circle", "rc_"],
    "taluka": ["taluka", "tehsil", "tahsil", "block"],
    "district": ["district", "dist"],
    "cluster": ["cluster"],
}


def detect_columns(df: pd.DataFrame) -> dict:
    cols = list(df.columns)
    low = {c: str(c).lower() for c in cols}
    year = next((c for c in cols if re.fullmatch(r"(year|yr|crop_?year)", low[c])), None) or next(
        (c for c in cols if "year" in low[c]), None)
    yld = next((c for c in cols if "yield" in low[c] and "pred" not in low[c]), None)
    name_kw = re.compile(r"circle|taluka|tehsil|tahsil|block|district|dist\b|cluster|division|village|name|(^|_)(id|code)($|_)")
    latlon = re.compile(r"^(lat|latitude|lon|long|longitude|x|y)$")
    ids = [c for c in cols if c not in (year, yld)
           and (name_kw.search(low[c]) or not pd.api.types.is_numeric_dtype(df[c]))]
    feats = [c for c in cols if c not in ids + [year, yld]
             and pd.api.types.is_numeric_dtype(df[c]) and not latlon.match(low[c])]
    levels = {}
    for lvl, keys in LEVEL_KEYS.items():
        for c in ids:
            if any(k in low[c] for k in keys) and not re.search(r"(code|id)$", low[c]):
                levels[lvl] = c
                break
    return dict(year=year, yield_=yld, ids=ids, features=feats, levels=levels)


def clean_frame(df, year_col, yield_col, feats, max_missing=0.6):
    d = df.copy()
    d[year_col] = pd.to_numeric(d[year_col], errors="coerce")
    d = d[d[year_col].notna()].copy()
    d[year_col] = d[year_col].astype(int)
    if yield_col in d:
        d[yield_col] = pd.to_numeric(d[yield_col], errors="coerce")
        d.loc[d[yield_col] <= 0, yield_col] = np.nan  # 0 / negative yield = missing, never imputed
    for c in feats:
        d[c] = pd.to_numeric(d[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    dropped = []
    keep = []
    for c in feats:
        miss = d[c].isna().mean()
        if miss > max_missing:
            dropped.append((c, f"{miss:.0%} missing"))
        elif d[c].nunique(dropna=True) <= 1:
            dropped.append((c, "constant"))
        else:
            keep.append(c)
    return d.reset_index(drop=True), keep, pd.DataFrame(dropped, columns=["Dropped feature", "Reason"])


# =============================================================================
# 2. Feature engineering
# =============================================================================
_STAT = r"(max|mean|min|sum|std|median|avg)"


def engineer_features(df, feats, group_col=None, add_squares=False, ref_mask=None):
    """Label-free feature engineering driven by the column names that are present.
    If `ref_mask` (boolean Series) is given, baseline means/stds are computed from those rows only."""
    out = df.copy()
    created = []
    low = {c: c.lower() for c in feats}
    by_low = {v: k for k, v in low.items()}
    ref = out.loc[ref_mask] if (ref_mask is not None and ref_mask.any()) else out

    def add(name, ser):
        if name not in out.columns:
            out[name] = pd.Series(ser, index=out.index).replace([np.inf, -np.inf], np.nan)
            created.append(name)

    stems = {}
    for c in feats:
        m = re.match(rf"^(.*?)[_ ]?{_STAT}$", c, flags=re.I)
        if m:
            stems.setdefault(m.group(1), {})[m.group(2).lower()] = c
    for stem, d in stems.items():
        if "max" in d and "mean" in d:
            add(f"{stem}_max_minus_mean", out[d["max"]] - out[d["mean"]])
            add(f"{stem}_max_over_mean", out[d["max"]] / out[d["mean"]].replace(0, np.nan))
        if "max" in d and "min" in d:
            add(f"{stem}_range", out[d["max"]] - out[d["min"]])

    for c in feats:  # SAR cross-polarisation
        if "vh" in low[c]:
            tgt = low[c].replace("vh", "vv")
            if tgt in by_low:
                vv = by_low[tgt]
                if ref[c].median() < 0:  # dB values -> difference
                    add(f"{c}_minus_{vv}", out[c] - out[vv])
                else:
                    add(f"{c}_over_{vv}", out[c] / out[vv].replace(0, np.nan))

    def z(col):
        mu = ref[col].mean()
        sd = ref[col].std() + 1e-9
        return (out[col] - mu) / sd

    veg = [c for c in feats if re.search(r"ndvi|evi|fpar|lai", low[c])][:4]
    rain = [c for c in feats if re.search(r"rain|precip|ppt", low[c])][:2]
    for v in veg:
        for r in rain:
            add(f"{v}_x_{r}", z(v) * z(r))

    for c in feats:  # deviation from the group's own multi-year mean (computed on ref rows)
        if group_col and group_col in out:
            grp_means = ref.groupby(group_col, dropna=False)[c].mean()
            base = out[group_col].map(grp_means).fillna(ref[c].mean())
            dev = out[c] - base
        else:
            dev = out[c] - ref[c].mean()
        add(f"{c}_dev", dev.fillna(0))

    if add_squares:
        for c in feats:
            add(f"{c}_sq", z(c) ** 2)
    return out, created


def add_history_features(df, group_col, year_col, yield_col):
    """Previous-year yield and expanding mean of earlier yields (never uses the row's own or future yield)."""
    out = df.sort_values([group_col, year_col], kind="mergesort").copy()
    g = out.groupby(group_col, dropna=False)[yield_col]
    out["hist_prev_yield"] = g.transform(lambda s: s.ffill().shift(1))
    out["hist_mean_yield"] = g.transform(lambda s: s.expanding().mean().shift(1))
    return out.sort_index(), ["hist_prev_yield", "hist_mean_yield"]


# =============================================================================
# 3. Gap filling
# =============================================================================
def _imputers(seed=42, include_rf=True):
    d = {
        "Median": SimpleImputer(strategy="median"),
        "KNN (k=5)": KNNImputer(n_neighbors=5),
        "Iterative (BayesianRidge)": IterativeImputer(estimator=BayesianRidge(), max_iter=15, random_state=seed),
    }
    if include_rf:
        d["MissForest-like (RandomForest)"] = IterativeImputer(
            estimator=RandomForestRegressor(n_estimators=40, min_samples_leaf=2, n_jobs=-1, random_state=seed),
            max_iter=4, random_state=seed)
    return d


def _prep_for_impute(X, bounds=None):
    """Remove infinities, winsorise extreme values (0.5%-99.5%) and z-score each column.
    If `bounds` is passed, reuse (lo, hi, mu, sd) fitted on training rows to avoid leakage."""
    X = X.replace([np.inf, -np.inf], np.nan).astype(float)
    if bounds is None:
        lo = X.quantile(0.005)
        hi = X.quantile(0.995)
        Xc = X.clip(lower=lo, upper=hi, axis=1)
        mu = Xc.mean()
        sd = Xc.std().replace(0, 1).fillna(1)
        bounds = (lo, hi, mu, sd)
    else:
        lo, hi, mu, sd = bounds
        Xc = X.clip(lower=lo, upper=hi, axis=1)
    return (Xc - mu) / sd, bounds


def evaluate_imputers(X: pd.DataFrame, frac=0.1, seed=42, max_rows=2500):
    rng = np.random.default_rng(seed)
    Xp, _ = _prep_for_impute(X)
    Xs = Xp.sample(min(len(Xp), max_rows), random_state=seed).reset_index(drop=True)
    arr = Xs.values.astype(float)
    obs = np.argwhere(~np.isnan(arr))
    if len(obs) < 10:
        return pd.DataFrame({"Imputer": ["Median"], "Normalised RMSE (lower = better)": [np.nan]})
    pick = obs[rng.choice(len(obs), size=max(10, int(frac * len(obs))), replace=False)]
    truth = arr[pick[:, 0], pick[:, 1]]
    masked = arr.copy()
    masked[pick[:, 0], pick[:, 1]] = np.nan
    rows = []
    for name, imp in _imputers(seed).items():
        try:
            filled = imp.fit_transform(masked)
            err = filled[pick[:, 0], pick[:, 1]] - truth
            score = float(np.sqrt(np.mean(err ** 2)))
            rows.append((name, score if np.isfinite(score) else np.nan))
        except Exception:
            rows.append((name, np.nan))
    rep = pd.DataFrame(rows, columns=["Imputer", "Normalised RMSE (lower = better)"])
    return rep.sort_values("Normalised RMSE (lower = better)").reset_index(drop=True)


def auto_impute(X: pd.DataFrame, auto=True, seed=42, fit_mask=None):
    """Returns (filled frame, report frame, chosen imputer name).
    If `fit_mask` is provided, imputer parameters are fitted only on `fit_mask` rows and applied to all rows."""
    X = X.replace([np.inf, -np.inf], np.nan)
    if not X.isna().any().any():
        return X.copy(), pd.DataFrame({"Info": ["No missing values in the selected features"]}), "None needed"
    empty = [c for c in X.columns if X[c].isna().all()]
    Xv = X.drop(columns=empty)
    use_fit = fit_mask if (fit_mask is not None and fit_mask.sum() >= 10) else pd.Series(True, index=Xv.index)
    Xv_fit = Xv.loc[use_fit]

    if auto:
        rep = evaluate_imputers(Xv_fit, seed=seed)
        order = list(rep.dropna().iloc[:, 0])
    else:
        rep = pd.DataFrame({"Imputer": ["Iterative (BayesianRidge)"], "Normalised RMSE (lower = better)": [np.nan]})
        order = ["Iterative (BayesianRidge)", "KNN (k=5)"]
    order += [n for n in ("Median",) if n not in order]

    Xp_fit, bounds = _prep_for_impute(Xv_fit)
    Xp_all, _ = _prep_for_impute(Xv, bounds=bounds)
    _, _, mu, sd = bounds

    best, arr, failed = None, None, []
    for name in order:
        try:
            imp = _imputers(seed)[name]
            imp.fit(Xp_fit.values)
            out = imp.transform(Xp_all.values)
            if out.shape == Xp_all.shape and np.isfinite(out).all():
                best, arr = name, out
                break
            failed.append(name)
        except Exception:
            failed.append(name)
    if arr is None:
        best = "Median"
        med = Xp_fit.median().fillna(0)
        arr = Xp_all.fillna(med).fillna(0).values
    filled = pd.DataFrame(arr, columns=Xv.columns, index=X.index) * sd + mu
    for c in empty:
        filled[c] = 0.0
    notes = []
    if empty:
        notes.append(f"empty columns set to 0: {', '.join(empty)}")
    if failed:
        notes.append(f"skipped (failed): {', '.join(failed)}")
    if notes:
        rep = pd.concat([rep, pd.DataFrame({"Imputer": ["NOTE: " + "; ".join(notes)],
                                            "Normalised RMSE (lower = better)": [np.nan]})], ignore_index=True)
    return filled[list(X.columns)], rep, best


# =============================================================================
# 4. Correlation report
# =============================================================================
def correlation_table(df, feats, yield_col, group_col=None, thr=0.10):
    lab = df[df[yield_col].notna()].copy()
    y = lab[yield_col]
    y_dev = y - (lab.groupby(group_col, dropna=False)[yield_col].transform("mean") if group_col else y.mean())
    Xf = lab[feats].apply(lambda s: s.fillna(s.median()))
    try:
        mi = mutual_info_regression(Xf, y, random_state=0)
    except Exception:
        mi = np.full(len(feats), np.nan)
    rows = []
    for c, m in zip(feats, mi):
        x_dev = lab[c] - (lab.groupby(group_col, dropna=False)[c].transform("mean") if group_col else lab[c].mean())
        rows.append(dict(Feature=c,
                         Pearson=lab[c].corr(y), Spearman=lab[c].corr(y, method="spearman"),
                         Within_cluster_Pearson=x_dev.corr(y_dev), Mutual_info=m))
    t = pd.DataFrame(rows)
    mi_cut = t["Mutual_info"].median()
    keep = ((t["Pearson"].abs() >= thr) | (t["Within_cluster_Pearson"].abs() >= thr) | (t["Mutual_info"] >= mi_cut))
    t["Suggestion"] = np.where(keep, "keep", "weak - consider removing")
    t["_s"] = t[["Pearson", "Spearman", "Within_cluster_Pearson"]].abs().max(axis=1)
    return t.sort_values("_s", ascending=False).drop(columns="_s").reset_index(drop=True)


def collinear_pairs(df, feats, thr=0.95):
    c = df[feats].corr().abs()
    pairs = [(a, b, c.loc[a, b]) for i, a in enumerate(feats) for b in feats[i + 1:] if c.loc[a, b] >= thr]
    return pd.DataFrame(pairs, columns=["Feature A", "Feature B", "|r|"]).sort_values("|r|", ascending=False)


# =============================================================================
# 5. Models, weights, validation, ensemble
# =============================================================================
class KerasNet:
    """Optional deep models (ANN / CNN / CNN-LSTM) with a scikit-learn-like API."""

    def __init__(self, kind="ANN", epochs=150, batch_size=32, seed=42):
        self.kind, self.epochs, self.batch_size, self.seed = kind, epochs, batch_size, seed

    def _build(self, n):
        from tensorflow.keras import layers, models
        if self.kind == "ANN":
            return models.Sequential([layers.Input((n,)), layers.Dense(64, activation="relu"), layers.Dropout(0.1),
                                      layers.Dense(32, activation="relu"), layers.Dense(1)])
        body = [layers.Input((n, 1)), layers.Conv1D(32, 2, padding="same", activation="relu"),
                layers.MaxPooling1D(2, padding="same")]
        body += [layers.LSTM(32)] if self.kind == "CNN-LSTM" else [layers.Flatten()]
        return models.Sequential(body + [layers.Dense(32, activation="relu"), layers.Dense(1)])

    def _shape(self, X):
        X = np.asarray(X, dtype="float32")
        return X if self.kind == "ANN" else X.reshape(X.shape[0], X.shape[1], 1)

    def fit(self, X, y, sample_weight=None):
        import tensorflow as tf
        from tensorflow.keras import callbacks
        tf.keras.utils.set_random_seed(self.seed)
        self.sc_ = StandardScaler().fit(X)
        Xs = self._shape(self.sc_.transform(X))
        self.m_ = self._build(np.asarray(X).shape[1])
        self.m_.compile(optimizer="adam", loss="mse")
        self.m_.fit(Xs, np.asarray(y, "float32"), sample_weight=sample_weight, epochs=self.epochs,
                    batch_size=self.batch_size, verbose=0,
                    callbacks=[callbacks.EarlyStopping(monitor="loss", patience=15, restore_best_weights=True)])
        return self

    def predict(self, X):
        return self.m_.predict(self._shape(self.sc_.transform(X)), verbose=0).ravel()


def _make_torch_module(kind, n):
    import torch.nn as nn
    if kind == "MLP":
        return nn.Sequential(nn.Linear(n, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 64), nn.ReLU(),
                             nn.Linear(64, 1))

    class SeqNet(nn.Module):
        def __init__(self):
            super().__init__()
            if kind == "CNN1D":
                self.conv = nn.Sequential(nn.Conv1d(1, 32, 3, padding=1), nn.ReLU(),
                                          nn.Conv1d(32, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool1d(4))
                self.head = nn.Sequential(nn.Flatten(), nn.Linear(32 * 4, 32), nn.ReLU(), nn.Linear(32, 1))
            else:
                self.rnn = (nn.LSTM if kind == "LSTM" else nn.GRU)(1, 32, batch_first=True)
                self.head = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))

        def forward(self, x):                      # x: (batch, n_features)
            if kind == "CNN1D":
                return self.head(self.conv(x.unsqueeze(1)))
            out, _ = self.rnn(x.unsqueeze(-1))     # features treated as a sequence
            return self.head(out[:, -1])

    return SeqNet()


class TorchNet:
    """PyTorch regressor (MLP / CNN1D / LSTM / GRU) with a scikit-learn-like API.
    Supports sample weights, internal validation split and early stopping."""

    def __init__(self, kind="MLP", epochs=300, lr=2e-3, batch_size=64, patience=25, seed=42):
        self.kind, self.epochs, self.lr = kind, epochs, lr
        self.batch_size, self.patience, self.seed = batch_size, patience, seed

    def fit(self, X, y, sample_weight=None):
        import torch
        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        torch.manual_seed(self.seed)
        self.dev_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.sc_ = StandardScaler().fit(np.asarray(X, dtype=float))
        Xs = torch.tensor(self.sc_.transform(np.asarray(X, dtype=float)), dtype=torch.float32)
        ys = torch.tensor(np.asarray(y, dtype="float32")).view(-1, 1)
        ws = torch.ones_like(ys) if sample_weight is None else torch.tensor(
            np.asarray(sample_weight, dtype="float32")).view(-1, 1)
        n = len(Xs)
        idx = torch.randperm(n, generator=gen)
        nv = int(0.1 * n) if n >= 60 else 0
        va, tr = idx[:nv], idx[nv:]
        dev = self.dev_
        self.m_ = _make_torch_module(self.kind, Xs.shape[1]).to(dev)
        opt = torch.optim.AdamW(self.m_.parameters(), lr=self.lr, weight_decay=1e-3)
        best, best_state, bad = float("inf"), None, 0
        for _ in range(self.epochs):
            self.m_.train()
            perm = tr[torch.randperm(len(tr), generator=gen)]
            for i in range(0, len(perm), self.batch_size):
                b = perm[i:i + self.batch_size]
                xb, yb, wb = Xs[b].to(dev), ys[b].to(dev), ws[b].to(dev)
                opt.zero_grad()
                loss = (wb * (self.m_(xb) - yb) ** 2).mean()
                loss.backward()
                opt.step()
            self.m_.eval()
            with torch.no_grad():
                sel = va if nv else tr
                cur = float((ws[sel].to(dev) * (self.m_(Xs[sel].to(dev)) - ys[sel].to(dev)) ** 2).mean())
            if cur < best - 1e-6:
                best, bad = cur, 0
                best_state = {k: v.detach().clone() for k, v in self.m_.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            self.m_.load_state_dict(best_state)
        return self

    def predict(self, X):
        import torch
        self.m_.eval()
        with torch.no_grad():
            xs = torch.tensor(self.sc_.transform(np.asarray(X, dtype=float)), dtype=torch.float32).to(self.dev_)
            return self.m_(xs).cpu().numpy().ravel()


def available_models(include_deep=False, seed=42, light=False, include_torch=False):
    nt, gb, bo = (100, 150, 200) if light else (300, 300, 400)
    f = {
        "Ridge": lambda: Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=10.0))]),
        "Lasso": lambda: Pipeline([("sc", StandardScaler()), ("m", Lasso(alpha=0.05, max_iter=20000))]),
        "ElasticNet": lambda: Pipeline([("sc", StandardScaler()), ("m", ElasticNet(alpha=0.05, l1_ratio=0.5, max_iter=20000))]),
        "KNN": lambda: Pipeline([("sc", StandardScaler()), ("m", KNeighborsRegressor(n_neighbors=7, weights="distance"))]),
        "SVR": lambda: Pipeline([("sc", StandardScaler()), ("m", SVR(C=3.0, epsilon=0.05))]),
        "MLP (ANN)": lambda: Pipeline([("sc", StandardScaler()), ("m", MLPRegressor(
            hidden_layer_sizes=(64, 32), alpha=1e-2, max_iter=800, early_stopping=True, random_state=seed))]),
        "Random Forest": lambda: RandomForestRegressor(n_estimators=nt, min_samples_leaf=2, n_jobs=-1, random_state=seed),
        "Extra Trees": lambda: ExtraTreesRegressor(n_estimators=nt, min_samples_leaf=2, n_jobs=-1, random_state=seed),
        "Gradient Boosting": lambda: GradientBoostingRegressor(n_estimators=gb, learning_rate=0.05, max_depth=3,
                                                              subsample=0.8, random_state=seed),
    }
    try:
        import xgboost as xgb
        f["XGBoost"] = lambda: xgb.XGBRegressor(n_estimators=bo, learning_rate=0.05, max_depth=4, subsample=0.8,
                                                colsample_bytree=0.8, objective="reg:squarederror",
                                                random_state=seed, n_jobs=-1)
    except ImportError:
        pass
    try:
        import lightgbm as lgb
        f["LightGBM"] = lambda: lgb.LGBMRegressor(n_estimators=bo, learning_rate=0.05, num_leaves=15, subsample=0.8,
                                                  colsample_bytree=0.8, random_state=seed, verbose=-1)
    except ImportError:
        pass
    if light:  # slow models dropped in light mode
        for k in ("SVR", "MLP (ANN)"):
            f.pop(k, None)
    if include_deep:
        for k in ("ANN", "CNN", "CNN-LSTM"):
            f[f"{k} (Keras)"] = (lambda kk=k: KerasNet(kk, seed=seed))
    if include_torch:
        for k in ("MLP", "CNN1D", "LSTM", "GRU"):
            f[f"{k} (PyTorch)"] = (lambda kk=k: TorchNet(kk, seed=seed))
    return f


def make_sample_weights(df, group_col, year_col, yield_col, half_life=None, cluster_weighting=True):
    """Weight = recency decay x cluster stability (inverse coefficient of variation of yield)."""
    w = np.ones(len(df))
    if half_life:
        w *= 0.5 ** ((df[year_col].max() - df[year_col].values) / float(half_life))
    if cluster_weighting and group_col:
        g = df.groupby(group_col, dropna=False)[yield_col]
        cv = (g.transform("std") / g.transform("mean")).fillna(g.transform("std").median() / df[yield_col].mean())
        cw = 1.0 / (cv.fillna(cv.median()).values + 0.05)
        cw = np.clip(cw / np.nanmean(cw), 0.5, 2.0)
        w *= cw
    return w / w.mean()


def _fit(model, X, y, w):
    if w is not None:
        try:
            if isinstance(model, Pipeline):
                model.fit(X, y, **{f"{model.steps[-1][0]}__sample_weight": w})
            else:
                model.fit(X, y, sample_weight=w)
            return model
        except TypeError:
            pass
        except ValueError as e:
            if "sample_weight" not in str(e):
                raise
    model.fit(X, y)
    return model


def make_cv_splits(X, years, groups=None, strategy="loyo", n_splits=5, seed=42):
    """Build train/test index splits for Leave-One-Year-Out (loyo), GroupKFold (group), or KFold (kfold)."""
    years = np.asarray(years)
    uy = np.unique(years[~pd.isna(years)])

    if strategy == "group" and groups is not None:
        g_arr = np.asarray(groups)
        n_groups = len(np.unique(g_arr[~pd.isna(g_arr)]))
        if n_groups >= 2:
            gkf = GroupKFold(n_splits=min(n_splits, n_groups))
            return list(gkf.split(X, groups=g_arr))

    if strategy == "loyo" and len(uy) >= 3:
        return [(np.where(years != u)[0], np.where(years == u)[0]) for u in uy]

    kf = KFold(n_splits=min(n_splits, len(X)), shuffle=True, random_state=seed)
    return list(kf.split(X))


def cross_validate(factories, X, y, years, w=None, groups=None, strategy="loyo", seed=42, progress=None):
    """Cross-validate models using Leave-One-Year-Out (LOYO), GroupKFold, or KFold."""
    splits = make_cv_splits(X, years, groups=groups, strategy=strategy, seed=seed)
    oof, errors = {}, {}
    y = np.asarray(y, dtype=float)
    for i, (name, fac) in enumerate(factories.items()):
        if progress:
            progress(i / max(len(factories), 1), f"Validating ({strategy.upper()}) {name}")
        pred = np.full(len(y), np.nan)
        try:
            for tr, te in splits:
                mu, sd = y[tr].mean(), y[tr].std() + 1e-9
                m = _fit(fac(), X.iloc[tr], (y[tr] - mu) / sd, None if w is None else w[tr])
                pred[te] = m.predict(X.iloc[te]) * sd + mu
            oof[name] = pred
        except Exception as e:  # keep going if one model fails
            errors[name] = str(e)[:150]
    return oof, errors


def metrics_table(oof, y):
    rows = []
    for n, p in oof.items():
        ok = ~np.isnan(p)
        if not ok.any():
            continue
        rows.append(dict(Model=n, R2=r2_score(y[ok], p[ok]),
                         RMSE=float(np.sqrt(mean_squared_error(y[ok], p[ok]))),
                         MAE=mean_absolute_error(y[ok], p[ok]),
                         MAPE_pct=float(np.mean(np.abs((y[ok] - p[ok]) / y[ok])) * 100)))
    return pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)


def ensemble_weights(metrics, top_k=5):
    top = metrics.sort_values("RMSE").head(top_k)
    pos = top[top["R2"] > 0]
    top = pos if len(pos) else top.head(1)
    w = 1.0 / top["RMSE"] ** 2
    return pd.Series((w / w.sum()).values, index=top["Model"].values).to_dict()


def fit_and_predict(factories, weights, X_lab, y_lab, X_new, w=None, predict_models=None):
    """Fit models on all labelled data.
    - `predict_models`: iterable of model names to predict (defaults to all `factories`).
    - `weights`: dict of {model_name: weight} used to compute the weighted ensemble `ens`.
    """
    mu, sd = y_lab.mean(), y_lab.std() + 1e-9
    names_to_fit = list(dict.fromkeys(list(predict_models or factories.keys()) + list(weights.keys())))
    preds, fitted, fit_errors = {}, {}, {}
    for name in names_to_fit:
        if name not in factories:
            continue
        try:
            m = _fit(factories[name](), X_lab, (y_lab - mu) / sd, w)
            preds[name] = m.predict(X_new) * sd + mu
            fitted[name] = m
        except Exception as e:
            fit_errors[name] = str(e)[:150]
    active_w = {n: wt for n, wt in weights.items() if n in preds}
    w_sum = sum(active_w.values()) or 1.0
    ens = sum((active_w[n] / w_sum) * preds[n] for n in active_w) if active_w else np.zeros(len(X_new))
    return preds, ens, fitted, fit_errors


def feature_importance(X, y, w=None, seed=42, light=False):
    nt = 100 if light else 300
    out = pd.DataFrame({"Feature": X.columns})
    rf = RandomForestRegressor(n_estimators=nt, min_samples_leaf=2, n_jobs=-1, random_state=seed).fit(X, y, sample_weight=w)
    out["RandomForest_importance"] = rf.feature_importances_
    et = ExtraTreesRegressor(n_estimators=nt, min_samples_leaf=2, n_jobs=-1, random_state=seed).fit(X, y, sample_weight=w)
    out["ExtraTrees_importance"] = et.feature_importances_
    try:
        import xgboost as xgb
        out["XGBoost_importance"] = xgb.XGBRegressor(n_estimators=150 if light else 300, learning_rate=0.05, max_depth=4,
                                                    random_state=seed).fit(X, y, sample_weight=w).feature_importances_
    except Exception:
        pass
    return out.sort_values("RandomForest_importance", ascending=False).reset_index(drop=True)


# =============================================================================
# 6. Ground evidence: names, news, reports, CCE
# =============================================================================
DEFAULT_ALIASES = {  # old / variant spelling -> current name (user can edit in the app)
    "osmanabad": "dharashiv", "usmanabad": "dharashiv",
    "aurangabad": "chhatrapati sambhajinagar", "sambhajinagar": "chhatrapati sambhajinagar",
    "chhatrapati sambhaji nagar": "chhatrapati sambhajinagar",
    "ahmednagar": "ahilyanagar", "ahmadnagar": "ahilyanagar", "ahilya nagar": "ahilyanagar",
    "buldana": "buldhana", "gondiya": "gondia", "yeotmal": "yavatmal",
    "nasik": "nashik", "sholapur": "solapur", "amaravati": "amravati",
}
MARATHI_ALIASES = {
    "लातूर": "latur", "नागपूर": "nagpur", "पुणे": "pune", "नाशिक": "nashik", "ठाणे": "thane", "पालघर": "palghar",
    "रायगड": "raigad", "रत्नागिरी": "ratnagiri", "सिंधुदुर्ग": "sindhudurg", "कोल्हापूर": "kolhapur",
    "सांगली": "sangli", "सातारा": "satara", "सोलापूर": "solapur", "अहिल्यानगर": "ahilyanagar",
    "अहमदनगर": "ahilyanagar", "धुळे": "dhule", "नंदुरबार": "nandurbar", "जळगाव": "jalgaon",
    "छत्रपती संभाजीनगर": "chhatrapati sambhajinagar", "औरंगाबाद": "chhatrapati sambhajinagar",
    "जालना": "jalna", "बीड": "beed", "धाराशिव": "dharashiv", "उस्मानाबाद": "dharashiv", "नांदेड": "nanded",
    "हिंगोली": "hingoli", "परभणी": "parbhani", "बुलढाणा": "buldhana", "अकोला": "akola", "वाशिम": "washim",
    "अमरावती": "amravati", "यवतमाळ": "yavatmal", "वर्धा": "wardha", "भंडारा": "bhandara", "गोंदिया": "gondia",
    "चंद्रपूर": "chandrapur", "गडचिरोली": "gadchiroli", "मुंबई": "mumbai",
}
CROP_MARATHI = {"paddy": "भात", "rice": "भात", "soybean": "सोयाबीन", "cotton": "कापूस", "tur": "तूर",
                "jowar": "ज्वारी", "maize": "मका", "bajra": "बाजरी", "sugarcane": "ऊस", "gram": "हरभरा",
                "wheat": "गहू", "onion": "कांदा", "groundnut": "भुईमूग"}


def all_aliases(user_aliases=None):
    """User-editable English aliases + built-in Marathi district names."""
    return {**MARATHI_ALIASES, **(user_aliases or {})}


def marathi_names_for(canon):
    return [k for k, v in MARATHI_ALIASES.items() if v == canon]


_STOP = re.compile(r"\b(taluka|tahsil|tehsil|circle|mandal|district|dist|block|tq|tal)\b")
_PUNCT = re.compile(r"[!-/:-@\[-`{-~।॥“”‘’–—]+")
_DEVNUM = str.maketrans("०१२३४५६७८९", "0123456789")


def _clean(s):
    s = str(s).lower().translate(_DEVNUM)
    return " ".join(_PUNCT.sub(" ", s).split())


def _alias_regex(aliases):
    keys = set(aliases) | set(aliases.values())
    asc = [k for k in keys if k and k.isascii()]
    dev = [k for k in keys if k and not k.isascii()]
    parts = []
    if asc:
        parts.append(r"\b(?:" + "|".join(sorted(map(re.escape, asc), key=len, reverse=True)) + r")\b")
    if dev:
        parts.append("(?:" + "|".join(sorted(map(re.escape, dev), key=len, reverse=True)) + ")")
    return re.compile("|".join(parts))


def _alias_sub(rx, aliases, s):
    out = rx.sub(lambda m: " " + aliases.get(m.group(0), m.group(0)) + " ", s)
    return " ".join(out.split())


def norm_name(s, aliases):
    s = _STOP.sub(" ", str(s).lower())
    return _alias_sub(_alias_regex(aliases), aliases, _clean(s))


def build_region_list(df, level_cols, aliases):
    """level_cols: {'circle': colname, ...} -> DataFrame(region, level, canon)."""
    rows = []
    for lvl, col in level_cols.items():
        if col and col in df:
            for v in df[col].dropna().unique():
                c = norm_name(v, aliases)
                if len(c) >= 3:
                    rows.append((str(v), lvl, c))
    return pd.DataFrame(rows, columns=["region", "level", "canon"]).drop_duplicates()


NEG = {"severe": ["drought", "dry spell", "crop failure", "crop loss", "washed away", "submerged", "devastat",
                  "wilted", "dried up", "total loss", "heavy loss",
                  "दुष्काळ", "पावसाचा खंड", "पीक वाया", "पिके वाया", "करपली", "करपले", "नापिकी"],
       "moderate": ["flood", "excess rain", "heavy rain", "waterlogging", "hailstorm", "pest", "bollworm",
                    "mosaic", "stem borer", "blast", "delayed monsoon", "rainfall deficit", "deficit rain",
                    "damage", "affected", "dip in yield", "yield loss", "lower yield",
                    "अतिवृष्टी", "पूर", "गारपीट", "कीड", "खोडकिडा", "रोग", "पाणी साचले", "नुकसान", "बाधित"],
       "mild": ["erratic", "untimely", "stress", "below normal", "lower sowing", "reduced sowing",
                "अनियमित", "अवकाळी", "कमी पाऊस", "पेरणी लांबली"]}
POS = ["bumper", "good yield", "favourable", "favorable", "above normal", "surplus", "good rainfall",
       "healthy crop", "record production", "normal monsoon",
       "चांगला पाऊस", "भरघोस", "बंपर", "समाधानकारक पाऊस", "चांगले उत्पादन"]
GENERIC_CROP_WORDS = ["kharif", "crop", "crops", "farmer", "farmers", "खरीप", "पीक", "पिके", "पिका", "शेतकरी", "शेतकऱ्य"]
SEV_PCT = {"severe": 20.0, "moderate": 10.0, "mild": 4.0}
POS_PCT = -4.0
_PCT = re.compile(r"(\d{1,3}(?:\.\d+)?)\s?(?:%|per ?cent|percent|टक्के|टक्का)", re.I)
_LOSSW = re.compile(r"damage|loss|affected|declin|drop|fall|reduc|lower|deficit|hit|destroy|wash|"
                    r"नुकसान|घट|कमी|वाया|बाधित|करपल|खंड", re.I)
_YLD = re.compile(r"(\d+(?:[.,]\d+)?)\s*(kg|quintals?|qtl|q|tonnes?|tons?|t)\s*(?:/|per)\s*(?:ha|hectare)", re.I)
_YLD_MR = re.compile(r"(?:(\d+(?:[.,]\d+)?)\s*(क्विंटल|किलो|टन)\s*(?:प्रति\s*)?(?:हेक्टर|हेक्टरी))|"
                     r"(?:हेक्टरी\s*(\d+(?:[.,]\d+)?)\s*(क्विंटल|किलो|टन))")
_MR_UNIT = {"क्विंटल": "quintal", "किलो": "kg", "टन": "tonne"}


def _to_unit(val, from_u, to_u):
    f = from_u.lower()
    kg = val * (100 if f.startswith(("quintal", "qtl", "q")) else 1000 if f.startswith(("t", "ton")) else 1)
    return kg if to_u == "kg/ha" else kg / 100 if to_u == "q/ha" else kg / 1000


def analyse_text(text, regions, crop_words, default_year, aliases, source="", unit="kg/ha", url="", year_hint=None):
    """Find (region, year, damage %, stated yield) statements in English or Marathi text."""
    if regions.empty:
        return []
    aliases = all_aliases(aliases)
    text = str(text).translate(_DEVNUM)
    sents = [s.strip() for s in re.split(r"(?<=[.!?।])\s+|\n+", text) if s.strip()]
    rx = _alias_regex(aliases)
    cw = [w.lower() for w in crop_words] + [CROP_MARATHI[w.lower()] for w in crop_words if w.lower() in CROP_MARATHI] \
        + GENERIC_CROP_WORDS
    out = []
    prev_hit, prev_txt = None, ""
    for ch in sents:
        canon_txt = _alias_sub(rx, aliases, _clean(ch))
        hit = regions[regions["canon"].apply(lambda c: re.search(rf"\b{re.escape(c)}\b", canon_txt) is not None)]
        ctx_txt = ch
        if hit.empty and prev_hit is not None:
            hit, ctx_txt = prev_hit, prev_txt + " " + ch
        prev_hit, prev_txt = (hit if not hit.empty and ctx_txt == ch else None), ch
        if hit.empty:
            continue
        low = ctx_txt.lower()
        if not any(w in low for w in cw):
            continue
        sev = next((k for k in ("severe", "moderate", "mild") if any(w in low for w in NEG[k])), None)
        pos = any(w in low for w in POS)
        dmg, kind = None, ""
        cl = ch.lower()
        for m in _PCT.finditer(cl):
            v = float(m.group(1))
            if v > 100:
                continue
            ctx = cl[max(0, m.start() - 80): m.end() + 80]
            if _LOSSW.search(ctx):
                near = cl[max(0, m.start() - 40): m.end() + 40]
                if re.search(r"rain|monsoon|पाऊस|मान्सून", near):
                    dmg, kind = v * 0.3, "rainfall deviation x0.3 (heuristic)"
                else:
                    dmg, kind = v, "stated damage/loss %"
                break
        if dmg is None and sev:
            dmg, kind = SEV_PCT[sev], f"keyword severity: {sev}"
        elif dmg is None and pos:
            dmg, kind = POS_PCT, "positive keywords"
        sy = None
        ym = _YLD.search(ch)
        if ym:
            sy = _to_unit(float(ym.group(1).replace(",", ".")), ym.group(2), unit)
        else:
            mm = _YLD_MR.search(ch)
            if mm:
                val, u = (mm.group(1), mm.group(2)) if mm.group(1) else (mm.group(3), mm.group(4))
                sy = _to_unit(float(val.replace(",", ".")), _MR_UNIT[u], unit)
        if dmg is None and sy is None:
            continue
        yrs = [int(y) for y in re.findall(r"\b(20[1-4]\d)\b", ctx_txt)]
        yr = year_hint or (max(yrs) if yrs else default_year)
        for _, r in hit.iterrows():
            out.append(dict(use=True, year=int(yr), region=r["region"], level=r["level"], damage_pct=dmg,
                            basis=kind, stated_yield=sy, source=source, url=url, snippet=ctx_txt[:300]))
    return out


def read_report_file(name, data: bytes, regions, crop_words, default_year, aliases, unit="kg/ha"):
    """Word / Excel / CSV / txt report uploaded by the user -> evidence rows."""
    ext = name.lower().rsplit(".", 1)[-1]
    rows = []
    if ext == "docx":
        import docx
        d = docx.Document(io.BytesIO(data))
        text = "\n".join(p.text for p in d.paragraphs)
        for t in d.tables:
            for r in t.rows:
                text += "\n" + " ; ".join(c.text for c in r.cells)
        rows += analyse_text(text, regions, crop_words, default_year, aliases, source=name, unit=unit)
    elif ext in ("xlsx", "xls", "csv"):
        sheets = {"csv": pd.read_csv(io.BytesIO(data))} if ext == "csv" else pd.read_excel(io.BytesIO(data), sheet_name=None)
        for sh in sheets.values():
            ycol = next((c for c in sh.columns if "year" in str(c).lower()), None)
            dcol = [c for c in sh.columns if re.search(r"damage|loss", str(c).lower())
                    and pd.api.types.is_numeric_dtype(sh[c])]
            for _, r in sh.iterrows():
                txt = " ; ".join(f"{c}: {v}" for c, v in r.items() if pd.notna(v))
                if dcol and pd.notna(r[dcol[0]]):
                    txt += f" . {r[dcol[0]]}% crop damage"
                hint = int(r[ycol]) if ycol and pd.notna(r[ycol]) else None
                rows += analyse_text(txt + ". crop", regions, crop_words, default_year, aliases,
                                     source=name, unit=unit, year_hint=hint)
    else:
        rows += analyse_text(data.decode("utf-8", "ignore"), regions, crop_words, default_year, aliases,
                             source=name, unit=unit)
    return rows


def fetch_google_news(region, crop, year, max_items=8, timeout=15):
    """Headlines from Google News RSS (needs internet)."""
    import urllib.parse
    import xml.etree.ElementTree as ET
    import requests
    q = f'{region} Maharashtra {crop} (drought OR flood OR "crop damage" OR yield OR "dry spell") {year}'
    url = "https://news.google.com/rss/search?" + urllib.parse.urlencode(
        {"q": q, "hl": "en-IN", "gl": "IN", "ceid": "IN:en"})
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=timeout)
    r.raise_for_status()
    items = []
    for it in ET.fromstring(r.content).iter("item"):
        try:
            pub = parsedate_to_datetime(it.findtext("pubDate"))
        except Exception:
            continue
        if not (pd.Timestamp(year=year, month=6, day=1, tz=pub.tzinfo) <= pd.Timestamp(pub)
                <= pd.Timestamp(year=year + 1, month=3, day=31, tz=pub.tzinfo)):
            continue
        desc = re.sub(r"<[^>]+>", " ", unescape(it.findtext("description") or ""))
        src = it.findtext("source") or "Google News"
        items.append(dict(title=it.findtext("title") or "", text=f"{it.findtext('title')}. {desc}",
                          link=it.findtext("link") or "", source=src, date=pub.date().isoformat()))
        if len(items) >= max_items:
            break
    return items


NEWS_SOURCE_GROUPS = {
    "English press (state & national)": dict(lang="en", engine="google", examples="The Hindu, Times of India, Hindustan Times, Indian Express, Mid-day, Free Press Journal, Nagpur Today, Pune Mirror",
        domains=["thehindu.com", "timesofindia.indiatimes.com", "hindustantimes.com", "indianexpress.com",
                 "business-standard.com", "thehindubusinessline.com", "mid-day.com", "freepressjournal.in",
                 "nagpurtoday.in", "punemirror.com"]),
    "Marathi press (state & local)": dict(lang="mr", engine="google", examples="Lokmat, Loksatta, eSakal, Maharashtra Times, Pudhari, Divya Marathi, ABP Majha, TV9 Marathi, Saam TV, News18 Lokmat",
        domains=["lokmat.com", "loksatta.com", "esakal.com", "maharashtratimes.com", "pudhari.news",
                 "divyamarathi.bhaskar.com", "abpmajha.abplive.com", "tv9marathi.com", "saamtv.com",
                 "lokmat.news18.com", "marathi.hindustantimes.com"]),
    "Agriculture press": dict(lang="both", engine="google", examples="Agrowon, Krishi Jagran, Rural Voice, Down To Earth",
        domains=["agrowon.com", "krishijagran.com", "ruralvoice.in", "downtoearth.org.in"]),
    "Government & IMD": dict(lang="en", engine="google", examples="PIB, Maharashtra Government, Maharashtra Agriculture Dept, IMD",
        domains=["pib.gov.in", "maharashtra.gov.in", "mahaagri.gov.in", "imd.gov.in"]),
    "Bing News (open web)": dict(lang="both", engine="bing", examples="any other site Bing News indexes", domains=[]),
}
SEARCH_TOPICS = {
    "Drought / dry spell": (['drought', '"dry spell"', '"rainfall deficit"'], ['दुष्काळ', '"पावसाचा खंड"', '"कमी पाऊस"']),
    "Flood / excess rain": (['flood', '"heavy rain"', 'waterlogging', 'hailstorm'], ['अतिवृष्टी', 'पूर', 'गारपीट']),
    "Crop damage / loss": (['"crop damage"', '"crop loss"', 'panchnama'], ['"पीक नुकसान"', '"पिकांचे नुकसान"', 'पंचनामे']),
    "Pests & disease": (['pest', 'disease', 'bollworm', '"yellow mosaic"'], ['कीड', 'रोग', '"किडीचा प्रादुर्भाव"']),
    "Crop insurance (PMFBY) claims": (['"crop insurance"', 'PMFBY'], ['पीकविमा', '"पीक विमा"']),
    "Yield / production estimate": (['yield', 'production', 'CCE'], ['उत्पादन', 'उत्पन्न', '"पीक कापणी"']),
    "Sowing & monsoon progress": (['sowing', 'monsoon'], ['पेरणी', 'मान्सून']),
}
_NEWS_HEADERS = {"User-Agent": "Mozilla/5.0"}


def _title_key(t):
    t = re.sub(r"\s+[-–|]\s+[^-–|]{2,45}$", "", str(t))
    return _clean(t)


def _similar(a, b, thr=0.82):
    if not a or not b:
        return False
    if a == b:
        return True
    ta, tb = set(a.split()), set(b.split())
    if ta and tb and len(ta & tb) / len(ta | tb) >= 0.7:
        return True
    return difflib.SequenceMatcher(None, a, b).ratio() >= thr


class Deduper:
    """Remembers every article already kept (same link or near-identical headline) so it is never shown twice."""

    def __init__(self):
        self.keys, self.links = [], set()

    def is_dup(self, title, link=""):
        k = _title_key(title)
        if (link and link in self.links) or any(_similar(k, o) for o in self.keys):
            return True
        self.keys.append(k)
        if link:
            self.links.add(link)
        return False


def dedupe_evidence(df):
    """Keep one row per story for each region and year."""
    if df is None or df.empty:
        return df
    keep, seen = [], {}
    for idx, row in df.iterrows():
        g = (str(row["region"]).lower(), str(row["year"]))
        key = _title_key(str(row["snippet"])[:140])
        lst = seen.setdefault(g, [])
        if any(_similar(key, o) for o in lst):
            continue
        lst.append(key)
        keep.append(idx)
    return df.loc[keep].reset_index(drop=True)


def _parse_rss(content):
    import urllib.parse
    import xml.etree.ElementTree as ET
    items = []
    for it in ET.fromstring(content).iter("item"):
        d = {c.tag.split("}")[-1].lower(): (c.text or "") for c in it}
        link = d.get("link", "")
        if "bing.com" in link and "url=" in link:
            link = urllib.parse.parse_qs(urllib.parse.urlparse(link).query).get("url", [link])[0]
        try:
            pub = parsedate_to_datetime(d.get("pubdate", ""))
        except Exception:
            continue
        title = d.get("title", "")
        desc = re.sub(r"<[^>]+>", " ", unescape(d.get("description", "")))
        desc = " ".join(desc.split())
        text = desc if desc.lower().startswith(title.lower()[:40]) and desc else f"{title}. {desc}"
        items.append(dict(title=title, text=text, link=link, source=d.get("source", "") or "news", pub=pub))
    return items


def fetch_news_multi(region, crop, year, groups, topics, extra="", aliases=None, deduper=None, per_query=12,
                     timeout=15, pause=0.3, sub_progress=None):
    """Search the chosen source groups for one region and season. Returns (articles, stats, errors)."""
    import time
    import urllib.parse
    import requests
    dd = deduper or Deduper()
    al = all_aliases(aliases)
    canon = norm_name(region, al)
    mr_names = marathi_names_for(canon)
    en_terms = " OR ".join(t for tp in topics for t in SEARCH_TOPICS[tp][0])
    mr_terms = " OR ".join(t for tp in topics for t in SEARCH_TOPICS[tp][1])
    crop_mr = CROP_MARATHI.get(str(crop).lower(), crop)
    start, end = pd.Timestamp(year=year, month=6, day=1), pd.Timestamp(year=year + 1, month=3, day=31)
    dates = f"after:{year}-06-01 before:{year + 1}-03-31"
    arts, stats, errors = [], {}, []

    def run(label, url):
        if sub_progress:
            sub_progress(label)
        try:
            r = requests.get(url, headers=_NEWS_HEADERS, timeout=timeout)
            r.raise_for_status()
            got = dup = 0
            for it in _parse_rss(r.content):
                pub = pd.Timestamp(it["pub"]).tz_localize(None) if pd.Timestamp(it["pub"]).tzinfo else pd.Timestamp(it["pub"])
                if not (start <= pub <= end):
                    continue
                if dd.is_dup(it["title"], it["link"]):
                    dup += 1
                    continue
                it.update(date=pub.date().isoformat(), group=label)
                arts.append(it)
                got += 1
                if got >= per_query:
                    break
            s_ = stats.setdefault(label, dict(articles=0, duplicates=0))
            s_["articles"] += got
            s_["duplicates"] += dup
        except Exception as e:
            errors.append(f"{region} {year} [{label}]: {str(e)[:70]}")
        time.sleep(pause)

    for label in groups:
        spec = NEWS_SOURCE_GROUPS[label]
        langs = ["en", "mr"] if spec["lang"] == "both" else [spec["lang"]]
        for lg in langs:
            place = region if lg == "en" or not mr_names else mr_names[0]
            cropw = crop if lg == "en" else crop_mr
            terms = en_terms if lg == "en" else mr_terms
            if spec["engine"] == "google":
                site = "(" + " OR ".join(f"site:{d}" for d in spec["domains"]) + ")"
                q = f'"{place}" {cropw} ({terms}) {extra} {site} {dates}'
                url = "https://news.google.com/rss/search?" + urllib.parse.urlencode(
                    {"q": q, "hl": "en-IN" if lg == "en" else "mr", "gl": "IN", "ceid": "IN:en" if lg == "en" else "IN:mr"})
            else:
                q = f'{place} {"Maharashtra " if lg == "en" else ""}{cropw} ({terms}) {extra}'
                url = "https://www.bing.com/news/search?" + urllib.parse.urlencode(
                    {"q": q, "format": "rss", "setlang": "en-IN" if lg == "en" else "mr-IN", "cc": "IN"})
            run(label + (" (Marathi)" if lg == "mr" else ""), url)
    return arts, stats, errors


def aggregate_evidence(pred_df, evid, level_cols, aliases, year_col, cap_neg=40.0, cap_pos=5.0):
    """For each prediction row take the most specific evidence available (circle > taluka > district > cluster)."""
    res = pd.DataFrame(index=pred_df.index, columns=["Ground_damage_pct", "Ground_stated_yield", "Ground_level", "Ground_n"])
    if evid is None or evid.empty:
        return res
    ev = evid[evid["use"].astype(bool)].copy()
    for k in ("damage_pct", "stated_yield", "year"):
        ev[k] = pd.to_numeric(ev[k], errors="coerce")
    ev = ev[ev["year"].notna()]
    ev["canon"] = ev["region"].apply(lambda s: norm_name(s, aliases))
    for lvl in ("circle", "taluka", "district", "cluster"):
        col = level_cols.get(lvl)
        if not col or col not in pred_df:
            continue
        canon = pred_df[col].apply(lambda s: norm_name(s, aliases))
        e = ev[ev["level"] == lvl]
        if e.empty:
            continue
        g = e.groupby(["canon", "year"]).agg(d=("damage_pct", "mean"), s=("stated_yield", "mean"), n=("canon", "size"))
        for i in pred_df.index[res["Ground_level"].isna()]:
            k = (canon[i], int(pred_df.at[i, year_col]))
            if k in g.index:
                r = g.loc[k]
                res.at[i, "Ground_damage_pct"] = np.clip(r["d"], -cap_pos, cap_neg) if pd.notna(r["d"]) else np.nan
                res.at[i, "Ground_stated_yield"] = r["s"]
                res.at[i, "Ground_level"] = lvl
                res.at[i, "Ground_n"] = int(r["n"])
    return res


def attach_cce(pred_df, cce, cce_name_col, cce_year_col, cce_yield_col, data_name_col, aliases, year_col):
    canon = pred_df[data_name_col].apply(lambda s: norm_name(s, aliases))
    c = cce[[cce_name_col, cce_year_col, cce_yield_col]].copy()
    c["canon"] = c[cce_name_col].apply(lambda s: norm_name(s, aliases))
    c["yr"] = pd.to_numeric(c[cce_year_col], errors="coerce")
    c["y"] = pd.to_numeric(c[cce_yield_col], errors="coerce")
    g = c.groupby(["canon", "yr"])["y"].mean()
    return pd.Series([g.get((canon[i], pred_df.at[i, year_col]), np.nan) for i in pred_df.index], index=pred_df.index)


def final_yield(model_yield, damage_pct, stated, cce, strength=0.5, w_stated=0.4, w_cce=0.8):
    """Ground knowledge first: CCE > news-stated yield > news damage % > model alone."""
    model_yield = np.asarray(model_yield, float)
    d = np.nan_to_num(np.asarray(damage_pct, float), nan=0.0)
    adj = model_yield * (1 - strength * d / 100.0)
    st = np.asarray(stated, float)
    s2 = np.where(~np.isnan(st), w_stated * st + (1 - w_stated) * adj, adj)
    cc = np.asarray(cce, float)
    fin = np.where(~np.isnan(cc), w_cce * cc + (1 - w_cce) * s2, s2)
    basis = np.where(~np.isnan(cc), "CCE yield",
             np.where(~np.isnan(st), "News/report stated yield",
              np.where(d != 0, "News/report damage %", "Model only")))
    return fin, basis
