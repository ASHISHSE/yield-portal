"""
yield_core.py - engine for the Crop Yield Prediction app (no Streamlit code here).

Pipeline
  1. detect columns -> clean -> drop unusable features
  2. label-free feature engineering (ratios, ranges, SAR cross-pol, NDVI x rain, cluster anomalies)
     + optional previous-year yield features (time-aware, no look-ahead)
  3. gap filling: several imputers are tested by hiding known values; the best one is used
  4. correlation report (Pearson, Spearman, within-cluster, mutual information)
  5. many models, validated leave-one-year-out; ensemble weighted by out-of-fold RMSE
  6. ground evidence (news / uploaded reports / CCE) -> adjustment of the model yield
"""
from __future__ import annotations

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
from sklearn.model_selection import KFold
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


def engineer_features(df, feats, group_col=None, add_squares=False):
    """Label-free feature engineering driven by the column names that are present."""
    out = df.copy()
    created = []
    low = {c: c.lower() for c in feats}
    by_low = {v: k for k, v in low.items()}

    def add(name, ser):
        if name not in out.columns:
            out[name] = pd.Series(ser).replace([np.inf, -np.inf], np.nan)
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
                if out[c].median() < 0:  # dB values -> difference
                    add(f"{c}_minus_{vv}", out[c] - out[vv])
                else:
                    add(f"{c}_over_{vv}", out[c] / out[vv].replace(0, np.nan))

    z = lambda s: (s - s.mean()) / (s.std() + 1e-9)
    veg = [c for c in feats if re.search(r"ndvi|evi|fpar|lai", low[c])][:4]
    rain = [c for c in feats if re.search(r"rain|precip|ppt", low[c])][:2]
    for v in veg:
        for r in rain:
            add(f"{v}_x_{r}", z(out[v]) * z(out[r]))

    for c in feats:  # deviation from the group's own multi-year mean (year-to-year signal)
        if group_col and group_col in out:
            dev = out[c] - out.groupby(group_col, dropna=False)[c].transform("mean")
        else:
            dev = out[c] - out[c].mean()
        add(f"{c}_dev", dev.fillna(0))

    if add_squares:
        for c in feats:
            add(f"{c}_sq", z(out[c]) ** 2)
    return out, created


def add_history_features(df, group_col, year_col, yield_col):
    """Previous-year yield and expanding mean of earlier yields (never uses the row's own or future yield)."""
    out = df.sort_values([group_col, year_col]).copy()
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


def evaluate_imputers(X: pd.DataFrame, frac=0.1, seed=42, max_rows=2500, include_rf=True):
    rng = np.random.default_rng(seed)
    Xs = X.sample(min(len(X), max_rows), random_state=seed).reset_index(drop=True)
    arr = Xs.values.astype(float)
    obs = np.argwhere(~np.isnan(arr))
    pick = obs[rng.choice(len(obs), size=max(10, int(frac * len(obs))), replace=False)]
    truth = arr[pick[:, 0], pick[:, 1]]
    masked = arr.copy()
    masked[pick[:, 0], pick[:, 1]] = np.nan
    sd = np.nanstd(arr, axis=0) + 1e-9
    rows = []
    for name, imp in _imputers(seed, include_rf).items():
        try:
            filled = imp.fit_transform(masked)
            err = (filled[pick[:, 0], pick[:, 1]] - truth) / sd[pick[:, 1]]
            rows.append((name, float(np.sqrt(np.mean(err ** 2)))))
        except Exception:
            rows.append((name, np.nan))
    rep = pd.DataFrame(rows, columns=["Imputer", "Normalised RMSE (lower = better)"])
    return rep.sort_values("Normalised RMSE (lower = better)").reset_index(drop=True)


def auto_impute(X: pd.DataFrame, auto=True, seed=42):
    """Returns (filled frame, report frame, chosen imputer name). Columns that are completely empty
    cannot be learned from, so they are filled with 0 (and listed in the report)."""
    if not X.isna().any().any():
        return X.copy(), pd.DataFrame({"Info": ["No missing values in the selected features"]}), "None needed"
    empty = [c for c in X.columns if X[c].isna().all()]
    Xv = X.drop(columns=empty)
    rep = evaluate_imputers(Xv, seed=seed) if auto else pd.DataFrame(
        {"Imputer": ["Iterative (BayesianRidge)"], "Normalised RMSE (lower = better)": [np.nan]})
    best = rep.dropna().iloc[0, 0] if rep.dropna().shape[0] else "Median"
    imp = _imputers(seed)[best]
    filled = pd.DataFrame(imp.fit_transform(Xv.values.astype(float)), columns=Xv.columns, index=X.index)
    for c in empty:
        filled[c] = 0.0
    if empty:
        rep = pd.concat([rep, pd.DataFrame({"Imputer": [f"WARNING: empty columns set to 0: {', '.join(empty)}"],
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
        torch.manual_seed(self.seed)
        self.dev_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.sc_ = StandardScaler().fit(np.asarray(X, dtype=float))
        Xs = torch.tensor(self.sc_.transform(np.asarray(X, dtype=float)), dtype=torch.float32)
        ys = torch.tensor(np.asarray(y, dtype="float32")).view(-1, 1)
        ws = torch.ones_like(ys) if sample_weight is None else torch.tensor(
            np.asarray(sample_weight, dtype="float32")).view(-1, 1)
        n = len(Xs)
        idx = torch.randperm(n)
        nv = int(0.1 * n) if n >= 60 else 0
        va, tr = idx[:nv], idx[nv:]
        dev = self.dev_
        self.m_ = _make_torch_module(self.kind, Xs.shape[1]).to(dev)
        opt = torch.optim.AdamW(self.m_.parameters(), lr=self.lr, weight_decay=1e-3)
        best, best_state, bad = float("inf"), None, 0
        for _ in range(self.epochs):
            self.m_.train()
            perm = tr[torch.randperm(len(tr))]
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


def cross_validate(factories, X, y, years, w=None, seed=42, progress=None):
    """Leave-one-year-out (falls back to 5-fold if fewer than 3 labelled years)."""
    years = np.asarray(years)
    uy = np.unique(years)
    if len(uy) >= 3:
        splits = [(np.where(years != u)[0], np.where(years == u)[0]) for u in uy]
    else:
        splits = list(KFold(5, shuffle=True, random_state=seed).split(X))
    oof, errors = {}, {}
    for i, (name, fac) in enumerate(factories.items()):
        if progress:
            progress(i / len(factories), f"Validating {name}")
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


def fit_and_predict(factories, weights, X_lab, y_lab, X_new, w=None):
    mu, sd = y_lab.mean(), y_lab.std() + 1e-9
    preds, fitted = {}, {}
    for name in weights:
        m = _fit(factories[name](), X_lab, (y_lab - mu) / sd, w)
        preds[name] = m.predict(X_new) * sd + mu
        fitted[name] = m
    ens = sum(weights[n] * preds[n] for n in weights)
    return preds, ens, fitted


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
_STOP = re.compile(r"\b(taluka|tahsil|tehsil|circle|mandal|district|dist|block|tq|tal)\b")


def _alias_regex(aliases):
    keys = set(aliases) | set(aliases.values())
    return re.compile(r"\b(" + "|".join(sorted(map(re.escape, keys), key=len, reverse=True)) + r")\b")


def norm_name(s, aliases):
    s = str(s).lower()
    s = _STOP.sub(" ", s)
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = " ".join(s.split())
    return _alias_regex(aliases).sub(lambda m: aliases.get(m.group(1), m.group(1)), s)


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
                  "wilted", "dried up", "total loss", "heavy loss"],
       "moderate": ["flood", "excess rain", "heavy rain", "waterlogging", "hailstorm", "pest", "bollworm",
                    "mosaic", "stem borer", "blast", "delayed monsoon", "rainfall deficit", "deficit rain",
                    "damage", "affected", "dip in yield", "yield loss", "lower yield"],
       "mild": ["erratic", "untimely", "stress", "below normal", "lower sowing", "reduced sowing"]}
POS = ["bumper", "good yield", "favourable", "favorable", "above normal", "surplus", "good rainfall",
       "healthy crop", "record production", "normal monsoon"]
SEV_PCT = {"severe": 20.0, "moderate": 10.0, "mild": 4.0}
POS_PCT = -4.0
_PCT = re.compile(r"(\d{1,3}(?:\.\d+)?)\s?(?:%|per ?cent|percent)", re.I)
_LOSSW = re.compile(r"damage|loss|affected|declin|drop|fall|reduc|lower|deficit|hit|destroy|wash", re.I)
_YLD = re.compile(r"(\d+(?:[.,]\d+)?)\s*(kg|quintals?|qtl|q|tonnes?|tons?|t)\s*(?:/|per)\s*(?:ha|hectare)", re.I)


def _to_unit(val, from_u, to_u):
    f = from_u.lower()
    kg = val * (100 if f.startswith(("quintal", "qtl", "q")) else 1000 if f.startswith(("t", "ton")) else 1)
    return kg if to_u == "kg/ha" else kg / 100 if to_u == "q/ha" else kg / 1000


def analyse_text(text, regions, crop_words, default_year, aliases, source="", unit="kg/ha", url="", year_hint=None):
    """Find (region, year, damage %, stated yield) statements in free text."""
    if regions.empty:
        return []
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    pat_alias = _alias_regex(aliases)
    cw = [w.lower() for w in crop_words] + ["kharif", "crop", "crops", "farmer", "farmers"]
    out = []
    prev_hit, prev_txt = None, ""
    for ch in sents:
        low = ch.lower()
        canon_txt = pat_alias.sub(lambda m: aliases.get(m.group(1), m.group(1)), re.sub(r"[^a-z0-9 ]+", " ", low))
        canon_txt = " ".join(canon_txt.split())
        hit = regions[regions["canon"].apply(lambda c: re.search(rf"\b{re.escape(c)}\b", canon_txt) is not None)]
        ctx_txt = ch
        if hit.empty and prev_hit is not None:      # region named in the previous sentence carries over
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
        for m in _PCT.finditer(ch.lower()):
            v = float(m.group(1))
            if v > 100:
                continue
            cl = ch.lower()
            ctx = cl[max(0, m.start() - 80): m.end() + 80]
            if _LOSSW.search(ctx):
                near = cl[max(0, m.start() - 40): m.end() + 40]
                if re.search(r"rain|monsoon", near):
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
    """Headlines from Google News RSS (needs internet). Swap for NewsAPI/GNews if you have a key."""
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
