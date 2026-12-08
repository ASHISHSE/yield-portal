"""
Crop Yield Predictor - desktop portal (PyQt5).
Run:  python portal.py        (keep yield_core.py in the same folder)

Developed by: Ashish Selokar  |  ashish111.selokar@gmail.com
"""
import datetime as dt
import importlib.util
import io
import multiprocessing
import os
import sys
import traceback

os.environ.setdefault("QT_API", "pyqt5")   # make matplotlib use PyQt5

import numpy as np
import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt5.QtCore import QAbstractTableModel, QModelIndex, Qt, QThread, pyqtSignal
from PyQt5.QtGui import QColor, QFont
from PyQt5.QtWidgets import (QAbstractItemView, QApplication, QButtonGroup, QCheckBox, QComboBox, QDialog,
                             QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame,
                             QGraphicsDropShadowEffect, QGridLayout, QHBoxLayout, QHeaderView, QInputDialog,
                             QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
                             QProgressBar, QPushButton, QScrollArea, QSpinBox, QStackedWidget, QTableView,
                             QTableWidget, QTableWidgetItem, QTabWidget, QTextEdit, QVBoxLayout, QWidget)

import yield_core as yc

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_TF = importlib.util.find_spec("tensorflow") is not None

# ----------------------------------------------------------------------------- theme
GREEN_DARK, GREEN, GOLD = "#0b3d2e", "#2e9e5b", "#f2b632"
QSS = f"""
QWidget {{ font-family: 'Segoe UI','Helvetica Neue',Arial; font-size: 13px; color: #1d2b24; }}
QWidget#page {{ background: #f3f6f4; }}
QScrollArea {{ background: #f3f6f4; border: none; }}
QFrame#sidebar {{ background: qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 {GREEN_DARK}, stop:1 #14573f); }}
QLabel#brand {{ color: white; font-size: 20px; font-weight: bold; }}
QLabel#brandSub {{ color: #a9d6bd; font-size: 11px; }}
QLabel#sideFoot {{ color: #a9d6bd; font-size: 10px; }}
QPushButton#nav {{ color: #d8efe3; text-align: left; padding: 11px 16px; border: none; border-radius: 10px;
                   font-size: 14px; background: transparent; }}
QPushButton#nav:hover {{ background: rgba(255,255,255,0.12); }}
QPushButton#nav:checked {{ background: {GOLD}; color: {GREEN_DARK}; font-weight: bold; }}
QFrame#header {{ background: white; border-bottom: 1px solid #e1e8e3; }}
QLabel#pageTitle {{ font-size: 20px; font-weight: bold; color: {GREEN_DARK}; }}
QFrame#card {{ background: white; border: 1px solid #e1e8e3; border-radius: 12px; }}
QFrame#hero {{ border-radius: 16px;
               background: qlineargradient(x1:0,y1:0,x2:1,y2:1, stop:0 {GREEN_DARK}, stop:1 {GREEN}); }}
QLabel#heroTitle {{ color: white; font-size: 26px; font-weight: bold; background: transparent; }}
QLabel#heroSub {{ color: #dff3e8; font-size: 13px; background: transparent; }}
QLabel#cardTitle {{ font-size: 15px; font-weight: bold; color: {GREEN_DARK}; }}
QLabel#stat {{ font-size: 24px; font-weight: bold; color: {GREEN}; }}
QLabel#statCap {{ color: #6b7d73; font-size: 11px; }}
QLabel#note {{ color: #6b7d73; }}
QPushButton#primary {{ background: {GREEN}; color: white; border: none; border-radius: 8px; padding: 9px 18px;
                       font-weight: bold; }}
QPushButton#primary:hover {{ background: #25834b; }}
QPushButton#primary:disabled {{ background: #a9c9b6; }}
QPushButton#secondary {{ background: #e8f3ec; color: {GREEN_DARK}; border: 1px solid #bcd8c7;
                         border-radius: 8px; padding: 8px 16px; }}
QPushButton#secondary:hover {{ background: #d8ecdf; }}
QTableView, QTableWidget {{ background: white; alternate-background-color: #f6faf7; gridline-color: #e6ece8;
                            selection-background-color: #cfe9d9; selection-color: {GREEN_DARK};
                            border: 1px solid #e1e8e3; border-radius: 6px; }}
QHeaderView::section {{ background: {GREEN_DARK}; color: white; padding: 6px; border: none; font-weight: bold; }}
QTabWidget::pane {{ border: 1px solid #e1e8e3; border-radius: 8px; background: white; top: -1px; }}
QTabBar::tab {{ padding: 8px 16px; background: #e8f3ec; border-top-left-radius: 8px; border-top-right-radius: 8px;
                margin-right: 2px; }}
QTabBar::tab:selected {{ background: {GREEN}; color: white; }}
QProgressBar {{ border: none; background: #dfe9e3; border-radius: 6px; text-align: center; height: 14px; }}
QProgressBar::chunk {{ background: {GREEN}; border-radius: 6px; }}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{ padding: 5px 8px; border: 1px solid #c9d8ce; border-radius: 6px;
                                                  background: white; min-height: 20px; }}
QListWidget {{ border: 1px solid #c9d8ce; border-radius: 6px; background: white; }}
QTextEdit {{ border: 1px solid #c9d8ce; border-radius: 6px; background: white; }}
QStatusBar {{ background: white; border-top: 1px solid #e1e8e3; }}
"""


# ----------------------------------------------------------------------------- small widgets / helpers
class Card(QFrame):
    def __init__(self, title=None, shadow=False):
        super().__init__()
        self.setObjectName("card")
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(16, 14, 16, 14)
        self.lay.setSpacing(10)
        if title:
            t = QLabel(title)
            t.setObjectName("cardTitle")
            self.lay.addWidget(t)
        if shadow:
            sh = QGraphicsDropShadowEffect(self)
            sh.setBlurRadius(18)
            sh.setOffset(0, 2)
            sh.setColor(QColor(0, 0, 0, 45))
            self.setGraphicsEffect(sh)


def btn(text, kind="primary", slot=None):
    b = QPushButton(text)
    b.setObjectName(kind)
    b.setCursor(Qt.PointingHandCursor)
    if slot:
        b.clicked.connect(slot)
    return b


def note(text):
    l = QLabel(text)
    l.setObjectName("note")
    l.setWordWrap(True)
    return l


class PandasModel(QAbstractTableModel):
    def __init__(self, df=None):
        super().__init__()
        self.df = df if df is not None else pd.DataFrame()

    def rowCount(self, parent=QModelIndex()):
        return len(self.df)

    def columnCount(self, parent=QModelIndex()):
        return self.df.shape[1]

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        if role == Qt.DisplayRole:
            v = self.df.iat[index.row(), index.column()]
            if isinstance(v, (float, np.floating)):
                return "" if np.isnan(v) else f"{v:.4g}" if abs(v) < 1e5 else f"{v:,.1f}"
            return "" if v is None else str(v)
        if role == Qt.TextAlignmentRole and pd.api.types.is_numeric_dtype(self.df.iloc[:, index.column()]):
            return int(Qt.AlignRight | Qt.AlignVCenter)
        return None

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role == Qt.DisplayRole:
            return str(self.df.columns[section]) if orientation == Qt.Horizontal else str(section + 1)
        return None


def make_table(min_h=220):
    t = QTableView()
    t.setAlternatingRowColors(True)
    t.setSelectionBehavior(QAbstractItemView.SelectRows)
    t.setEditTriggers(QAbstractItemView.NoEditTriggers)
    t.setMinimumHeight(min_h)
    t.verticalHeader().setDefaultSectionSize(26)
    return t


def set_table(view, df, max_rows=3000):
    df = df.head(max_rows) if df is not None else pd.DataFrame()
    view.setModel(PandasModel(df.reset_index(drop=True)))
    view.resizeColumnsToContents()
    for c in range(view.model().columnCount()):
        if view.columnWidth(c) > 320:
            view.setColumnWidth(c, 320)


def fill_widget_table(tw, df, check_col=None):
    tw.setRowCount(0)
    tw.setColumnCount(len(df.columns))
    tw.setHorizontalHeaderLabels([str(c) for c in df.columns])
    tw.setRowCount(len(df))
    for r in range(len(df)):
        for c, col in enumerate(df.columns):
            v = df.iat[r, c]
            if col == check_col:
                it = QTableWidgetItem()
                it.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
                it.setCheckState(Qt.Checked if bool(v) else Qt.Unchecked)
            else:
                if v is None or (isinstance(v, float) and np.isnan(v)):
                    txt = ""
                elif isinstance(v, (float, np.floating)):
                    txt = f"{v:.6g}"
                else:
                    txt = str(v)
                it = QTableWidgetItem(txt)
            tw.setItem(r, c, it)
    tw.resizeColumnsToContents()
    for c in range(tw.columnCount()):
        if tw.columnWidth(c) > 320:
            tw.setColumnWidth(c, 320)


def widget_table_to_df(tw, cols, check_col=None):
    rows = []
    for r in range(tw.rowCount()):
        row = {}
        for c, col in enumerate(cols):
            it = tw.item(r, c)
            if col == check_col:
                row[col] = it is not None and it.checkState() == Qt.Checked
            else:
                t = it.text().strip() if it is not None else ""
                row[col] = t if t != "" else None
        rows.append(row)
    return pd.DataFrame(rows, columns=cols)


def add_blank_row(tw, check_col=None, cols=None):
    r = tw.rowCount()
    tw.insertRow(r)
    for c in range(tw.columnCount()):
        it = QTableWidgetItem("")
        if cols and cols[c] == check_col:
            it.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
            it.setCheckState(Qt.Checked)
        tw.setItem(r, c, it)


def delete_selected_rows(tw):
    for r in sorted({i.row() for i in tw.selectedIndexes()}, reverse=True):
        tw.removeRow(r)


class MplCanvas(FigureCanvasQTAgg):
    def __init__(self, w=6, h=4):
        self.fig = Figure(figsize=(w, h), tight_layout=True)
        super().__init__(self.fig)
        self.setMinimumHeight(300)


def fill_combo(cb, items, current=None, none_opt=False):
    cb.blockSignals(True)
    cb.clear()
    items = [str(i) for i in items]
    if none_opt:
        items = ["(none)"] + items
    cb.addItems(items)
    if current is not None and str(current) in items:
        cb.setCurrentText(str(current))
    cb.blockSignals(False)


class Worker(QThread):
    done = pyqtSignal(object)
    failed = pyqtSignal(str)
    progress = pyqtSignal(float, str)

    def __init__(self, fn, callback):
        super().__init__()
        self.fn, self.callback = fn, callback

    def run(self):
        try:
            self.done.emit(self.fn(lambda f, m="": self.progress.emit(float(f), str(m))))
        except Exception:
            self.failed.emit(traceback.format_exc())


class CCEDialog(QDialog):
    def __init__(self, cols, levels, parent=None):
        super().__init__(parent)
        self.setWindowTitle("CCE file columns")
        f = QFormLayout(self)
        self.n, self.y, self.v, self.l = QComboBox(), QComboBox(), QComboBox(), QComboBox()
        for cb, items in ((self.n, cols), (self.y, cols), (self.v, cols), (self.l, levels)):
            cb.addItems([str(i) for i in items])
        f.addRow("Name column", self.n)
        f.addRow("Year column", self.y)
        f.addRow("CCE yield column", self.v)
        f.addRow("Matches data level", self.l)
        f.addRow(note("CCE yield must be in the same unit as the input file."))
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def values(self):
        return dict(name=self.n.currentText(), year=self.y.currentText(), yld=self.v.currentText(),
                    level=self.l.currentText())


EV_COLS = ["use", "year", "region", "level", "damage_pct", "basis", "stated_yield", "source", "url", "snippet"]
PAGES = ["Home", "1  Data", "2  Prepare", "3  Train", "4  Ground evidence", "5  Predictions", "6  Maps"]
ICONS = ["🏠", "📂", "🧪", "🤖", "📰", "📈", "🗺"]


# ----------------------------------------------------------------------------- main window
class Portal(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Crop Yield Predictor - Technology Based Yield Estimation")
        self.resize(1360, 860)
        self.raw = None
        self.det = None
        self.P = None          # prepared data
        self.T = None          # training results
        self.final = None
        self.cce_cfg = None
        self.cce_df = None
        self.gdf = None
        self._workers = []

        root = QWidget()
        self.setCentralWidget(root)
        h = QHBoxLayout(root)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)
        h.addWidget(self._build_sidebar())
        right = QVBoxLayout()
        right.setSpacing(0)
        h.addLayout(right, 1)
        right.addWidget(self._build_header())
        self.stack = QStackedWidget()
        right.addWidget(self.stack, 1)

        self.pbar = QProgressBar()
        self.pbar.setFixedWidth(260)
        self.pbar.setVisible(False)
        self.statusBar().addPermanentWidget(self.pbar)
        self.statusBar().showMessage("Ready. Open an input file on page 1.")

        for builder in (self.build_home, self.build_data, self.build_prepare, self.build_train,
                        self.build_ground, self.build_predict, self.build_maps):
            self.stack.addWidget(builder())
        self.go(0)

    # ---- chrome
    def _build_sidebar(self):
        sb = QFrame()
        sb.setObjectName("sidebar")
        sb.setFixedWidth(250)
        v = QVBoxLayout(sb)
        v.setContentsMargins(14, 22, 14, 14)
        v.setSpacing(4)
        b = QLabel("🌾 Yield Predictor")
        b.setObjectName("brand")
        s = QLabel("AI / ML crop yield portal")
        s.setObjectName("brandSub")
        v.addWidget(b)
        v.addWidget(s)
        v.addSpacing(18)
        self.nav = QButtonGroup(self)
        self.nav_btns = []
        for i, (ic, name) in enumerate(zip(ICONS, PAGES)):
            nb = QPushButton(f"{ic}   {name}")
            nb.setObjectName("nav")
            nb.setCheckable(True)
            nb.setCursor(Qt.PointingHandCursor)
            nb.clicked.connect(lambda _=False, k=i: self.go(k))
            self.nav.addButton(nb)
            self.nav_btns.append(nb)
            v.addWidget(nb)
        v.addStretch(1)
        f = QLabel("💻 Developed by Ashish Selokar\n📧 ashish111.selokar@gmail.com\n"
                   "Version 2.0 | Powered by Agricose\nLast Updated: 2026")
        f.setObjectName("sideFoot")
        f.setWordWrap(True)
        v.addWidget(f)
        return sb

    def _build_header(self):
        hd = QFrame()
        hd.setObjectName("header")
        hd.setFixedHeight(62)
        l = QHBoxLayout(hd)
        l.setContentsMargins(24, 0, 24, 0)
        self.title = QLabel("Home")
        self.title.setObjectName("pageTitle")
        l.addWidget(self.title)
        l.addStretch(1)
        self.lbl_engine = QLabel(f"PyTorch: {'available' if HAS_TORCH else 'not installed'}")
        self.lbl_engine.setObjectName("note")
        l.addWidget(self.lbl_engine)
        return hd

    def page_shell(self):
        w = QWidget()
        w.setObjectName("page")
        lay = QVBoxLayout(w)
        lay.setContentsMargins(24, 20, 24, 20)
        lay.setSpacing(16)
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setFrameShape(QFrame.NoFrame)
        sc.setWidget(w)
        return sc, lay

    def go(self, i):
        self.stack.setCurrentIndex(i)
        self.nav_btns[i].setChecked(True)
        self.title.setText(PAGES[i].strip())
        if i == 0:
            self.refresh_home()

    def run_bg(self, fn, callback, msg="Working ..."):
        w = Worker(fn, callback)
        self._workers.append(w)
        w.progress.connect(self._on_progress)
        w.done.connect(self._on_done)
        w.failed.connect(self._on_failed)
        self.pbar.setValue(0)
        self.pbar.setVisible(True)
        self.statusBar().showMessage(msg)
        QApplication.setOverrideCursor(Qt.BusyCursor)
        w.start()

    def _on_progress(self, f, m):
        self.pbar.setValue(int(max(0, min(1, f)) * 100))
        if m:
            self.statusBar().showMessage(m)

    def _end_worker(self, w):
        QApplication.restoreOverrideCursor()
        self.pbar.setVisible(False)
        if w in self._workers:
            self._workers.remove(w)

    def _on_done(self, res):
        w = self.sender()
        self._end_worker(w)
        self.statusBar().showMessage("Done.", 5000)
        try:
            w.callback(res)
        except Exception:
            QMessageBox.critical(self, "Error", traceback.format_exc()[-1800:])

    def _on_failed(self, tb):
        self._end_worker(self.sender())
        self.statusBar().showMessage("Failed.", 5000)
        QMessageBox.critical(self, "Error", tb[-1800:])

    def warn(self, msg):
        QMessageBox.warning(self, "Please check", msg)

    # ---- config from page 1
    def cfg(self):
        if self.raw is None:
            raise ValueError("Open an input file first (page 1 Data).")
        levels = {l: cb.currentText() for l, cb in self.cb_levels.items() if cb.currentText() not in ("", "(none)")}
        if not levels:
            raise ValueError("Select at least one name column (circle / taluka / district / cluster).")
        feats = [self.lst_feats.item(i).text() for i in range(self.lst_feats.count())
                 if self.lst_feats.item(i).checkState() == Qt.Checked]
        if not feats:
            raise ValueError("Tick at least one input parameter.")
        return dict(year=self.cb_year.currentText(), yld=self.cb_yield.currentText(), levels=levels,
                    group=self.cb_group.currentText(), feats=feats, crop=self.ed_crop.text().strip() or "Paddy",
                    unit=self.cb_unit.currentText(), pred_to=self.sp_pred.value())

    # ========================================================================= HOME
    def build_home(self):
        sc, lay = self.page_shell()
        hero = QFrame()
        hero.setObjectName("hero")
        hl = QVBoxLayout(hero)
        hl.setContentsMargins(28, 24, 28, 24)
        t = QLabel("Technology Based Yield Estimation")
        t.setObjectName("heroTitle")
        s = QLabel("Satellite + rainfall parameters  ->  machine learning and PyTorch deep learning  ->  "
                   "ground-truth (news, reports, CCE)  ->  predicted yield and maps")
        s.setObjectName("heroSub")
        s.setWordWrap(True)
        hl.addWidget(t)
        hl.addWidget(s)
        lay.addWidget(hero)
        grid = QGridLayout()
        grid.setSpacing(14)
        self.chips = {}
        steps = [("📂 Data", "Open the Excel / CSV, check the column mapping.", 1),
                 ("🧪 Prepare", "Fill gaps, engineer features, view correlations.", 2),
                 ("🤖 Train", "Validate many models year by year, build the ensemble.", 3),
                 ("📰 Ground evidence", "News, damage reports, CCE yield, renamed places.", 4),
                 ("📈 Predictions", "Final yield, uncertainty band, Excel export.", 5),
                 ("🗺 Maps", "Colour any parameter or yield on your boundary file.", 6)]
        for k, (name, desc, page) in enumerate(steps):
            c = Card(shadow=True)
            tt = QLabel(name)
            tt.setObjectName("cardTitle")
            st = QLabel("-")
            st.setObjectName("stat")
            self.chips[page] = st
            c.lay.addWidget(tt)
            c.lay.addWidget(note(desc))
            c.lay.addWidget(st)
            c.lay.addWidget(btn("Open", "secondary", lambda _=False, p=page: self.go(p)))
            grid.addWidget(c, k // 3, k % 3)
        lay.addLayout(grid)
        lay.addStretch(1)
        return sc

    def refresh_home(self):
        ch = self.chips
        ch[1].setText("✔ loaded" if self.raw is not None else "not started")
        ch[2].setText(f"✔ {len(self.P['allf'])} features" if self.P else "not started")
        ch[3].setText(f"✔ {len(self.T['metrics'])} models" if self.T else "not started")
        n = len(self.evidence_df()) if hasattr(self, "tbl_ev") else 0
        ch[4].setText(f"{n} evidence rows")
        ch[5].setText(f"✔ {len(self.final)} rows" if self.final is not None else "not started")
        ch[6].setText("✔ boundary loaded" if self.gdf is not None else "not started")

    # ========================================================================= 1 DATA
    def build_data(self):
        sc, lay = self.page_shell()
        c = Card("Input file")
        row = QHBoxLayout()
        row.addWidget(btn("Open input file ...", "primary", self.open_input))
        self.lbl_file = QLabel("No file loaded")
        row.addWidget(self.lbl_file, 1)
        c.lay.addLayout(row)
        g = QGridLayout()
        g.setHorizontalSpacing(14)
        self.cb_year, self.cb_yield, self.cb_group = QComboBox(), QComboBox(), QComboBox()
        self.cb_levels = {l: QComboBox() for l in ("circle", "taluka", "district", "cluster")}
        self.ed_crop = QLineEdit("Paddy")
        self.cb_unit = QComboBox()
        self.cb_unit.addItems(["kg/ha", "q/ha", "t/ha"])
        self.sp_pred = QSpinBox()
        self.sp_pred.setRange(2000, 2100)
        self.sp_pred.setValue(dt.date.today().year)
        cells = [("Year column", self.cb_year), ("Yield column", self.cb_yield),
                 ("Cluster-wise grouping column", self.cb_group), ("Crop", self.ed_crop),
                 ("Circle column", self.cb_levels["circle"]), ("Taluka column", self.cb_levels["taluka"]),
                 ("District column", self.cb_levels["district"]), ("Cluster column", self.cb_levels["cluster"]),
                 ("Yield unit", self.cb_unit), ("Predict up to year", self.sp_pred)]
        for i, (lab, w) in enumerate(cells):
            g.addWidget(QLabel(lab), (i // 4) * 2, i % 4)
            g.addWidget(w, (i // 4) * 2 + 1, i % 4)
        c.lay.addLayout(g)
        for cb in [self.cb_year, self.cb_yield, *self.cb_levels.values()]:
            cb.currentIndexChanged.connect(self.refresh_summary)
        self.sp_pred.valueChanged.connect(self.refresh_summary)
        lay.addWidget(c)

        c2 = Card("Input parameters (tick the ones to use)")
        self.lst_feats = QListWidget()
        self.lst_feats.setMaximumHeight(170)
        c2.lay.addWidget(self.lst_feats)
        lay.addWidget(c2)

        self.stats = {}
        sr = QHBoxLayout()
        for key, cap in (("rows", "rows in file"), ("labelled", "years with yield"), ("last", "last year with yield"),
                         ("topred", "rows to predict")):
            sc_ = Card(shadow=True)
            v = QLabel("-")
            v.setObjectName("stat")
            cp = QLabel(cap)
            cp.setObjectName("statCap")
            sc_.lay.addWidget(v)
            sc_.lay.addWidget(cp)
            self.stats[key] = v
            sr.addWidget(sc_)
        lay.addLayout(sr)
        self.lbl_summary = note("")
        lay.addWidget(self.lbl_summary)
        c3 = Card("Preview")
        self.tbl_preview = make_table(260)
        c3.lay.addWidget(self.tbl_preview)
        lay.addWidget(c3)
        lay.addStretch(1)
        return sc

    def open_input(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open input file", "", "Data files (*.xlsx *.xls *.csv)")
        if not path:
            return
        try:
            if path.lower().endswith(".csv"):
                df = pd.read_csv(path)
            else:
                sheets = pd.ExcelFile(path).sheet_names
                sh = sheets[0]
                if len(sheets) > 1:
                    sh, ok = QInputDialog.getItem(self, "Sheet", "Choose sheet", sheets, 0, False)
                    if not ok:
                        return
                df = pd.read_excel(path, sheet_name=sh)
        except Exception as e:
            self.warn(f"Could not read the file:\n{e}")
            return
        df.columns = [str(c).strip() for c in df.columns]
        self.raw, self.det = df, yc.detect_columns(df)
        self.P = self.T = self.final = None
        d, cols = self.det, list(df.columns)
        self.lbl_file.setText(f"{os.path.basename(path)}   ({len(df):,} rows, {len(cols)} columns)")
        fill_combo(self.cb_year, cols, d["year"])
        fill_combo(self.cb_yield, cols, d["yield_"])
        for l, cb in self.cb_levels.items():
            fill_combo(cb, cols, d["levels"].get(l), none_opt=True)
        finest = next((d["levels"][l] for l in ("circle", "taluka", "district", "cluster") if l in d["levels"]), cols[0])
        fill_combo(self.cb_group, cols, finest)
        self.lst_feats.clear()
        for c in cols:
            if c in (self.cb_year.currentText(), self.cb_yield.currentText()):
                continue
            it = QListWidgetItem(c)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if c in d["features"] else Qt.Unchecked)
            self.lst_feats.addItem(it)
        set_table(self.tbl_preview, df.head(200))
        self.refresh_summary()
        self.statusBar().showMessage("File loaded.", 5000)

    def refresh_summary(self):
        if self.raw is None:
            return
        yr = pd.to_numeric(self.raw[self.cb_year.currentText()], errors="coerce")
        ys = pd.to_numeric(self.raw[self.cb_yield.currentText()], errors="coerce")
        lab = sorted(yr[ys.gt(0)].dropna().unique())
        self.stats["rows"].setText(f"{len(self.raw):,}")
        self.stats["labelled"].setText(str(len(lab)))
        if not lab:
            self.stats["last"].setText("-")
            self.stats["topred"].setText("0")
            self.lbl_summary.setText("No yield values found in the selected yield column.")
            return
        last = int(max(lab))
        pt = self.sp_pred.value()
        n_pred = int(((yr > last) & (yr <= pt)).sum() + ((yr <= last) & ~ys.gt(0)).sum())
        self.stats["last"].setText(str(last))
        self.stats["topred"].setText(f"{n_pred:,}")
        self.lbl_summary.setText(
            "Rows with a blank Yield (later years) are predicted. " +
            ("" if n_pred else "No rows to predict: add rows for later years with their parameter values and blank Yield."))

    # ========================================================================= 2 PREPARE
    def build_prepare(self):
        sc, lay = self.page_shell()
        c = Card("Gap filling and feature engineering")
        g = QHBoxLayout()
        self.sp_maxmiss = QDoubleSpinBox()
        self.sp_maxmiss.setRange(0.1, 0.95)
        self.sp_maxmiss.setSingleStep(0.05)
        self.sp_maxmiss.setValue(0.6)
        self.ck_auto = QCheckBox("Auto-select best gap-filling model")
        self.ck_auto.setChecked(True)
        self.ck_hist = QCheckBox("Use previous-year yield features")
        self.ck_hist.setChecked(True)
        self.ck_sq = QCheckBox("Add squared terms")
        g.addWidget(QLabel("Drop parameter if missing more than"))
        g.addWidget(self.sp_maxmiss)
        for w in (self.ck_auto, self.ck_hist, self.ck_sq):
            g.addWidget(w)
        g.addStretch(1)
        g.addWidget(btn("Run preparation", "primary", self.run_prepare))
        c.lay.addLayout(g)
        lay.addWidget(c)
        self.tabs_prep = QTabWidget()
        w1 = QWidget()
        l1 = QVBoxLayout(w1)
        self.tbl_corr = make_table(240)
        self.cv_corr = MplCanvas(7, 5)
        l1.addWidget(note("Within-cluster Pearson shows whether the year-to-year change of a parameter follows "
                          "the year-to-year change of yield (usually the more honest number)."))
        l1.addWidget(self.tbl_corr)
        l1.addWidget(self.cv_corr)
        self.tabs_prep.addTab(w1, "Correlation")
        w2 = QWidget()
        l2 = QVBoxLayout(w2)
        self.lbl_imp = QLabel("")
        self.tbl_imp = make_table(160)
        self.tbl_drop = make_table(120)
        l2.addWidget(self.lbl_imp)
        l2.addWidget(self.tbl_imp)
        l2.addWidget(QLabel("Dropped parameters"))
        l2.addWidget(self.tbl_drop)
        self.tabs_prep.addTab(w2, "Gap filling")
        self.txt_eng = QTextEdit()
        self.txt_eng.setReadOnly(True)
        self.tabs_prep.addTab(self.txt_eng, "Engineered features")
        w4 = QWidget()
        l4 = QVBoxLayout(w4)
        l4.addWidget(note("Untick weak features before training (default: weak ones are unticked)."))
        self.lst_keep = QListWidget()
        l4.addWidget(self.lst_keep)
        l4.addWidget(QLabel("Near-duplicate features (|r| >= 0.95)"))
        self.tbl_dup = make_table(120)
        l4.addWidget(self.tbl_dup)
        self.tabs_prep.addTab(w4, "Features to use")
        self.tabs_prep.setMinimumHeight(620)
        lay.addWidget(self.tabs_prep)
        lay.addStretch(1)
        return sc

    def run_prepare(self):
        try:
            cf = self.cfg()
        except ValueError as e:
            return self.warn(str(e))
        raw, mm = self.raw.copy(), self.sp_maxmiss.value()
        auto, hist_on, sq = self.ck_auto.isChecked(), self.ck_hist.isChecked(), self.ck_sq.isChecked()

        def job(progress):
            progress(0.1, "Cleaning ...")
            d, feats, dropped = yc.clean_frame(raw, cf["year"], cf["yld"], cf["feats"], mm)
            d = d[d[cf["year"]] <= cf["pred_to"]].reset_index(drop=True)
            progress(0.3, "Engineering features ...")
            fe, created = yc.engineer_features(d, feats, cf["group"], sq)
            hist = []
            if hist_on:
                fe, hist = yc.add_history_features(fe, cf["group"], cf["year"], cf["yld"])
            allf = [c for c in feats + created + hist if fe[c].notna().any()]
            created = [c for c in created if c in allf]
            hist = [c for c in hist if c in allf]
            progress(0.5, "Filling gaps (testing imputers) ...")
            X, rep, best = yc.auto_impute(fe[allf], auto)
            filled = fe.copy()
            filled[allf] = X
            progress(0.85, "Correlations ...")
            ct = yc.correlation_table(filled, allf, cf["yld"], cf["group"])
            cp = yc.collinear_pairs(filled, allf)
            return dict(df=filled, feats=feats, created=created, hist=hist, allf=allf, dropped=dropped, imp_rep=rep,
                        best=best, ct=ct, cp=cp, cf=cf)

        self.run_bg(job, self._prepare_done, "Preparing data ...")

    def _prepare_done(self, P):
        self.P, self.T, self.final = P, None, None
        fill_combo(self.cb_newslvl, list(P["cf"]["levels"]), "district")
        self.lbl_imp.setText(f"<b>Gap-filling model used:</b> {P['best']}")
        set_table(self.tbl_imp, P["imp_rep"])
        set_table(self.tbl_drop, P["dropped"])
        set_table(self.tbl_corr, P["ct"])
        set_table(self.tbl_dup, P["cp"])
        self.txt_eng.setPlainText(f"{len(P['created'])} engineered features:\n\n" + "\n".join(P["created"]) +
                                  ("\n\nHistory features:\n" + "\n".join(P["hist"]) if P["hist"] else ""))
        top = P["ct"].head(20).iloc[::-1]
        fig = self.cv_corr.fig
        fig.clear()
        ax = fig.add_subplot(111)
        yy = np.arange(len(top))
        ax.barh(yy - 0.2, top["Pearson"], 0.4, label="Pearson", color=GREEN)
        ax.barh(yy + 0.2, top["Within_cluster_Pearson"], 0.4, label="Within-cluster", color=GOLD)
        ax.set_yticks(yy)
        ax.set_yticklabels(top["Feature"], fontsize=8)
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_title("Correlation with yield (top 20)")
        ax.legend()
        self.cv_corr.draw()
        self.lst_keep.clear()
        keep = set(P["ct"].loc[P["ct"]["Suggestion"] == "keep", "Feature"])
        for f in P["allf"]:
            it = QListWidgetItem(f)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if f in keep else Qt.Unchecked)
            self.lst_keep.addItem(it)
        self.refresh_home()

    # ========================================================================= 3 TRAIN
    def build_train(self):
        sc, lay = self.page_shell()
        c = Card("Models and validation (leave-one-year-out)")
        r1 = QHBoxLayout()
        self.ck_torch = QCheckBox("Include PyTorch models (MLP, CNN1D, LSTM, GRU)")
        self.ck_torch.setEnabled(HAS_TORCH)
        self.ck_torch.setChecked(HAS_TORCH)
        self.ck_tf = QCheckBox("Include TensorFlow models")
        self.ck_tf.setEnabled(HAS_TF)
        self.ck_light = QCheckBox("Light mode (faster)")
        for w in (self.ck_torch, self.ck_tf, self.ck_light):
            w.stateChanged.connect(self.fill_model_list)
            r1.addWidget(w)
        r1.addStretch(1)
        c.lay.addLayout(r1)
        self.lst_models = QListWidget()
        self.lst_models.setMaximumHeight(190)
        c.lay.addWidget(self.lst_models)
        r2 = QHBoxLayout()
        self.sp_topk = QSpinBox()
        self.sp_topk.setRange(1, 12)
        self.sp_topk.setValue(5)
        self.sp_half = QSpinBox()
        self.sp_half.setRange(0, 10)
        self.sp_half.setValue(3)
        self.ck_cw = QCheckBox("Cluster-wise weights")
        self.ck_cw.setChecked(True)
        r2.addWidget(QLabel("Ensemble uses best N models"))
        r2.addWidget(self.sp_topk)
        r2.addWidget(QLabel("Recency half-life (years, 0 = off)"))
        r2.addWidget(self.sp_half)
        r2.addWidget(self.ck_cw)
        r2.addStretch(1)
        r2.addWidget(btn("Train models", "primary", self.run_train))
        c.lay.addLayout(r2)
        lay.addWidget(c)
        self.lbl_train = QLabel("")
        self.lbl_train.setWordWrap(True)
        lay.addWidget(self.lbl_train)
        self.tabs_train = QTabWidget()
        self.tbl_met = make_table(240)
        self.tabs_train.addTab(self.tbl_met, "Validation by model")
        w2 = QWidget()
        l2 = QVBoxLayout(w2)
        self.cv_sc = MplCanvas(6, 4.5)
        self.tbl_year = make_table(150)
        l2.addWidget(self.cv_sc)
        l2.addWidget(QLabel("Ensemble accuracy per held-out year (the last labelled year is a true forward test)"))
        l2.addWidget(self.tbl_year)
        self.tabs_train.addTab(w2, "Ensemble")
        self.tbl_fi = make_table(240)
        self.tabs_train.addTab(self.tbl_fi, "Feature importance")
        self.tabs_train.setMinimumHeight(560)
        lay.addWidget(self.tabs_train)
        lay.addStretch(1)
        self.fill_model_list()
        return sc

    def fill_model_list(self):
        facs = yc.available_models(self.ck_tf.isChecked(), light=self.ck_light.isChecked(),
                                   include_torch=self.ck_torch.isChecked())
        self.lst_models.clear()
        for k in facs:
            it = QListWidgetItem(k)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            heavy = "Keras" in k or ("PyTorch" in k and not k.startswith("MLP"))
            it.setCheckState(Qt.Unchecked if heavy else Qt.Checked)
            self.lst_models.addItem(it)

    def run_train(self):
        if not self.P:
            return self.warn("Run preparation first (page 2).")
        P = self.P
        chosen = [self.lst_models.item(i).text() for i in range(self.lst_models.count())
                  if self.lst_models.item(i).checkState() == Qt.Checked]
        feats_use = [self.lst_keep.item(i).text() for i in range(self.lst_keep.count())
                     if self.lst_keep.item(i).checkState() == Qt.Checked] or P["allf"]
        if not chosen:
            return self.warn("Tick at least one model.")
        facs_all = yc.available_models(self.ck_tf.isChecked(), light=self.ck_light.isChecked(),
                                       include_torch=self.ck_torch.isChecked())
        top_k, half, cw, cf = self.sp_topk.value(), self.sp_half.value(), self.ck_cw.isChecked(), P["cf"]

        def job(progress):
            df = P["df"]
            lab = df[df[cf["yld"]].notna()].reset_index(drop=True)
            new = df[df[cf["yld"]].isna() & (df[cf["year"]] <= cf["pred_to"])].reset_index(drop=True)
            w = yc.make_sample_weights(lab, cf["group"], cf["year"], cf["yld"], half or None, cw)
            facs = {k: facs_all[k] for k in chosen}
            yv = lab[cf["yld"]].values
            oof, errs = yc.cross_validate(facs, lab[feats_use], yv, lab[cf["year"]].values, w, progress=progress)
            if not oof:
                raise ValueError(f"All models failed: {errs}")
            met = yc.metrics_table(oof, yv)
            wts = yc.ensemble_weights(met, top_k)
            ens_oof = sum(wts[n] * oof[n] for n in wts)
            progress(0.95, "Final fit on all labelled years ...")
            preds, ens, _ = yc.fit_and_predict(facs, wts, lab[feats_use], yv, new[feats_use], w) if len(new) else (
                {}, np.array([]), {})
            imp = yc.feature_importance(lab[feats_use], yv, w)
            rmse = float(np.sqrt(np.mean((ens_oof - yv) ** 2)))
            r2 = 1 - ((ens_oof - yv) ** 2).sum() / ((yv - yv.mean()) ** 2).sum()
            rows = []
            for y_, g in pd.DataFrame({"Year": lab[cf["year"]], "obs": yv, "pred": ens_oof}).groupby("Year"):
                ss = ((g.obs - g.obs.mean()) ** 2).sum()
                rows.append(dict(Year=y_, n=len(g), RMSE=float(np.sqrt(np.mean((g.pred - g.obs) ** 2))),
                                 R2=np.nan if len(g) < 3 else float(1 - ((g.pred - g.obs) ** 2).sum() / max(ss, 1e-9))))
            return dict(metrics=met, weights=wts, errs=errs, ens_oof=ens_oof, lab=lab, new=new, preds=preds,
                        ens=ens, imp=imp, rmse=rmse, r2=float(r2), by_year=pd.DataFrame(rows), feats=feats_use)

        self.run_bg(job, self._train_done, "Training and validating models ...")

    def _train_done(self, T):
        self.T, self.final = T, None
        cf = self.P["cf"]
        txt = (f"<b>Ensemble out-of-year R2 = {T['r2']:.3f}, RMSE = {T['rmse']:.1f} {cf['unit']}</b><br>"
               "Weights: " + ", ".join(f"{k} {v:.2f}" for k, v in T["weights"].items()))
        if T["errs"]:
            txt += f"<br><span style='color:#b3261e'>Models that failed: {T['errs']}</span>"
        self.lbl_train.setText(txt)
        set_table(self.tbl_met, T["metrics"])
        set_table(self.tbl_year, T["by_year"])
        set_table(self.tbl_fi, T["imp"])
        yv = T["lab"][cf["yld"]].values
        fig = self.cv_sc.fig
        fig.clear()
        ax = fig.add_subplot(111)
        ax.scatter(yv, T["ens_oof"], s=10, alpha=0.5, color=GREEN)
        lo, hi = float(min(yv.min(), T["ens_oof"].min())), float(max(yv.max(), T["ens_oof"].max()))
        ax.plot([lo, hi], [lo, hi], color=GOLD, lw=1.5)
        ax.set_xlabel("Observed yield")
        ax.set_ylabel("Predicted (out-of-year)")
        ax.set_title("Ensemble validation")
        self.cv_sc.draw()
        self.refresh_home()

    # ========================================================================= 4 GROUND EVIDENCE
    def build_ground(self):
        sc, lay = self.page_shell()
        c1 = Card("Name changes / spellings (old name -> current name)")
        self.tbl_alias = QTableWidget()
        self.tbl_alias.setMinimumHeight(200)
        self.tbl_alias.setAlternatingRowColors(True)
        fill_widget_table(self.tbl_alias, pd.DataFrame(list(yc.DEFAULT_ALIASES.items()),
                                                       columns=["old_or_variant", "current_name"]))
        r = QHBoxLayout()
        r.addWidget(btn("Add row", "secondary", lambda: add_blank_row(self.tbl_alias)))
        r.addWidget(btn("Delete selected", "secondary", lambda: delete_selected_rows(self.tbl_alias)))
        r.addStretch(1)
        c1.lay.addWidget(self.tbl_alias)
        c1.lay.addLayout(r)
        lay.addWidget(c1)

        c2 = Card("Evidence sources")
        r1 = QHBoxLayout()
        r1.addWidget(btn("Load damage / drought reports ...", "primary", self.load_reports))
        self.sp_dflt = QSpinBox()
        self.sp_dflt.setRange(2000, 2100)
        self.sp_dflt.setValue(dt.date.today().year)
        r1.addWidget(QLabel("year to assume if a report has none"))
        r1.addWidget(self.sp_dflt)
        r1.addStretch(1)
        c2.lay.addLayout(r1)
        r2 = QHBoxLayout()
        self.cb_newslvl = QComboBox()
        self.sp_nreg = QSpinBox()
        self.sp_nreg.setRange(1, 200)
        self.sp_nreg.setValue(10)
        r2.addWidget(btn("Fetch news online", "primary", self.fetch_news))
        r2.addWidget(QLabel("at level"))
        r2.addWidget(self.cb_newslvl)
        r2.addWidget(QLabel("for the first N regions"))
        r2.addWidget(self.sp_nreg)
        r2.addStretch(1)
        c2.lay.addLayout(r2)
        r3 = QHBoxLayout()
        r3.addWidget(btn("Load CCE yield file ...", "primary", self.load_cce))
        self.lbl_cce = QLabel("No CCE file loaded")
        r3.addWidget(self.lbl_cce, 1)
        c2.lay.addLayout(r3)
        c2.lay.addWidget(note("Priority: CCE yield > yield stated in news/report > damage % > model only. "
                              "News reading is a keyword heuristic - review the table below."))
        lay.addWidget(c2)

        c3 = Card("Evidence table (untick 'use', edit values, add or delete rows)")
        self.tbl_ev = QTableWidget()
        self.tbl_ev.setMinimumHeight(300)
        self.tbl_ev.setAlternatingRowColors(True)
        fill_widget_table(self.tbl_ev, pd.DataFrame(columns=EV_COLS), "use")
        r4 = QHBoxLayout()
        r4.addWidget(btn("Add row", "secondary", lambda: add_blank_row(self.tbl_ev, "use", EV_COLS)))
        r4.addWidget(btn("Delete selected", "secondary", lambda: delete_selected_rows(self.tbl_ev)))
        r4.addStretch(1)
        c3.lay.addWidget(self.tbl_ev)
        c3.lay.addLayout(r4)
        lay.addWidget(c3)
        lay.addStretch(1)
        return sc

    def aliases(self):
        df = widget_table_to_df(self.tbl_alias, ["old_or_variant", "current_name"])
        return {str(a).lower().strip(): str(b).lower().strip() for a, b in zip(df.iloc[:, 0], df.iloc[:, 1])
                if a and b}

    def evidence_df(self):
        return widget_table_to_df(self.tbl_ev, EV_COLS, "use")

    def add_evidence(self, rows):
        if not rows:
            self.statusBar().showMessage("No evidence found in the sources.", 6000)
            return
        cur = self.evidence_df()
        new = pd.DataFrame(rows)[EV_COLS]
        df = pd.concat([cur, new], ignore_index=True).drop_duplicates(subset=["year", "region", "level", "snippet"])
        fill_widget_table(self.tbl_ev, df, "use")
        self.statusBar().showMessage(f"{len(rows)} evidence rows added.", 6000)
        self.refresh_home()

    def regions(self):
        return yc.build_region_list(self.P["df"], self.P["cf"]["levels"], self.aliases())

    def load_reports(self):
        if not self.P:
            return self.warn("Run preparation first (page 2).")
        files, _ = QFileDialog.getOpenFileNames(self, "Reports", "", "Reports (*.docx *.xlsx *.xls *.csv *.txt)")
        if not files:
            return
        cf, al, regs, rows = self.P["cf"], self.aliases(), self.regions(), []
        for p in files:
            try:
                with open(p, "rb") as fh:
                    rows += yc.read_report_file(os.path.basename(p), fh.read(), regs, [cf["crop"]],
                                                self.sp_dflt.value(), al, cf["unit"])
            except Exception as e:
                self.warn(f"{os.path.basename(p)}: {e}")
        self.add_evidence(rows)

    def fetch_news(self):
        if not self.P:
            return self.warn("Run preparation first (page 2).")
        P, cf, al = self.P, self.P["cf"], self.aliases()
        lvl = self.cb_newslvl.currentText()
        if not lvl:
            return self.warn("No name level available.")
        names = sorted(P["df"][cf["levels"][lvl]].dropna().astype(str).unique())[: self.sp_nreg.value()]
        d = P["df"]
        years = sorted(d.loc[d[cf["yld"]].isna() & (d[cf["year"]] <= cf["pred_to"]), cf["year"]].unique())
        if not years:
            return self.warn("No prediction years found.")
        regs = self.regions()

        def job(progress):
            rows, errs, k, tot = [], [], 0, len(names) * len(years)
            for n in names:
                for y in years:
                    try:
                        for it in yc.fetch_google_news(n, cf["crop"], int(y)):
                            rows += yc.analyse_text(it["text"], regs[regs["region"] == n], [cf["crop"]], int(y), al,
                                                    source=f"{it['source']} ({it['date']})", unit=cf["unit"],
                                                    url=it["link"], year_hint=int(y))
                    except Exception as e:
                        errs.append(f"{n} {y}: {str(e)[:80]}")
                    k += 1
                    progress(k / tot, f"News: {n} {y}")
            return rows, errs

        def done(res):
            self.add_evidence(res[0])
            if res[1]:
                self.warn("Some searches failed (internet?):\n" + "\n".join(res[1][:8]))

        self.run_bg(job, done, "Fetching news ...")

    def load_cce(self):
        if not self.P:
            return self.warn("Run preparation first (page 2).")
        p, _ = QFileDialog.getOpenFileName(self, "CCE file", "", "Data (*.xlsx *.xls *.csv)")
        if not p:
            return
        df = pd.read_csv(p) if p.lower().endswith(".csv") else pd.read_excel(p)
        df.columns = [str(c).strip() for c in df.columns]
        dlg = CCEDialog(list(df.columns), list(self.P["cf"]["levels"]), self)
        if dlg.exec_() == QDialog.Accepted:
            self.cce_df, self.cce_cfg = df, dlg.values()
            self.lbl_cce.setText(f"{os.path.basename(p)} ({len(df):,} rows)")

    # ========================================================================= 5 PREDICTIONS
    def build_predict(self):
        sc, lay = self.page_shell()
        c = Card("Ground-truth adjustment")
        g = QGridLayout()
        self.sp_strength = QDoubleSpinBox()
        self.sp_strength.setRange(0, 1)
        self.sp_strength.setSingleStep(0.1)
        self.sp_strength.setValue(0.5)
        self.sp_capneg = QSpinBox()
        self.sp_capneg.setRange(5, 80)
        self.sp_capneg.setValue(40)
        self.sp_cappos = QSpinBox()
        self.sp_cappos.setRange(0, 15)
        self.sp_cappos.setValue(5)
        self.sp_wst = QDoubleSpinBox()
        self.sp_wst.setRange(0, 1)
        self.sp_wst.setSingleStep(0.1)
        self.sp_wst.setValue(0.4)
        self.sp_wcce = QDoubleSpinBox()
        self.sp_wcce.setRange(0, 1)
        self.sp_wcce.setSingleStep(0.1)
        self.sp_wcce.setValue(0.8)
        for i, (lab, w) in enumerate([("News damage strength", self.sp_strength), ("Max damage applied (%)", self.sp_capneg),
                                      ("Max uplift applied (%)", self.sp_cappos), ("Weight: news-stated yield", self.sp_wst),
                                      ("Weight: CCE yield", self.sp_wcce)]):
            g.addWidget(QLabel(lab), 0, i)
            g.addWidget(w, 1, i)
        c.lay.addLayout(g)
        c.lay.addWidget(note("Satellite and rainfall inputs already reflect part of a drought, so a strength below 1 "
                             "avoids double counting."))
        r = QHBoxLayout()
        r.addWidget(btn("Compute final yield", "primary", self.compute_final))
        r.addWidget(btn("Export to Excel ...", "secondary", self.export_excel))
        r.addStretch(1)
        c.lay.addLayout(r)
        lay.addWidget(c)
        self.lbl_basis = QLabel("")
        lay.addWidget(self.lbl_basis)
        c2 = Card("Predicted yield")
        self.tbl_pred = make_table(300)
        self.cv_pred = MplCanvas(7, 3.5)
        c2.lay.addWidget(self.tbl_pred)
        c2.lay.addWidget(self.cv_pred)
        lay.addWidget(c2)
        lay.addStretch(1)
        return sc

    def compute_final(self):
        if not self.T:
            return self.warn("Train the models first (page 3).")
        T, P = self.T, self.P
        if len(T["new"]) == 0:
            return self.warn("No rows to predict. Add later-year rows with blank Yield to the input file.")
        cf, al = P["cf"], self.aliases()
        new = T["new"].copy()
        out = new[list(dict.fromkeys(list(cf["levels"].values()) + [cf["year"]]))].copy()
        for n, p in T["preds"].items():
            out[f"Pred ({n})"] = p
        out["Model ensemble"] = T["ens"]
        out["Model low (95%)"] = T["ens"] - 1.96 * T["rmse"]
        out["Model high (95%)"] = T["ens"] + 1.96 * T["rmse"]
        ag = yc.aggregate_evidence(new, self.evidence_df(), cf["levels"], al, cf["year"],
                                   self.sp_capneg.value(), self.sp_cappos.value())
        cce = pd.Series(np.nan, index=new.index)
        if self.cce_cfg:
            cc = self.cce_cfg
            cce = yc.attach_cce(new, self.cce_df, cc["name"], cc["year"], cc["yld"], cf["levels"][cc["level"]], al,
                                cf["year"])
        out = pd.concat([out, ag], axis=1)
        out["CCE_yield"] = cce
        fin, basis = yc.final_yield(out["Model ensemble"], out["Ground_damage_pct"].astype(float),
                                    out["Ground_stated_yield"].astype(float), out["CCE_yield"].astype(float),
                                    self.sp_strength.value(), self.sp_wst.value(), self.sp_wcce.value())
        out["FINAL predicted yield"] = fin
        out["Basis"] = basis
        self.final = out
        set_table(self.tbl_pred, out)
        self.lbl_basis.setText("<b>Basis:</b> " + ", ".join(f"{k}: {v}" for k, v in out["Basis"].value_counts().items()))
        yy = out.groupby(cf["year"])[["Model ensemble", "FINAL predicted yield"]].mean()
        fig = self.cv_pred.fig
        fig.clear()
        ax = fig.add_subplot(111)
        ax.plot(yy.index, yy["Model ensemble"], marker="o", color=GOLD, label="Model ensemble")
        ax.plot(yy.index, yy["FINAL predicted yield"], marker="o", color=GREEN, label="Final (with ground evidence)")
        ax.set_xticks(list(yy.index))
        ax.set_title("Average predicted yield by year")
        ax.legend()
        self.cv_pred.draw()
        self.refresh_home()

    def export_excel(self):
        if self.final is None:
            return self.warn("Compute the final yield first.")
        p, _ = QFileDialog.getSaveFileName(self, "Save results", "yield_predictions.xlsx", "Excel (*.xlsx)")
        if not p:
            return
        T, P, ev = self.T, self.P, self.evidence_df()
        with pd.ExcelWriter(p, engine="openpyxl") as xw:
            self.final.to_excel(xw, sheet_name="Predictions", index=False)
            T["metrics"].to_excel(xw, sheet_name="Validation", index=False)
            T["by_year"].to_excel(xw, sheet_name="Validation_by_year", index=False)
            P["ct"].to_excel(xw, sheet_name="Correlation", index=False)
            T["imp"].to_excel(xw, sheet_name="Feature_importance", index=False)
            P["imp_rep"].to_excel(xw, sheet_name="Gap_filling", index=False)
            pd.DataFrame({"engineered_feature": P["created"] + P["hist"]}).to_excel(
                xw, sheet_name="Engineered_features", index=False)
            if len(ev):
                ev.sort_values(["year", "region"]).to_excel(xw, sheet_name="News_evidence_by_year", index=False)
        self.statusBar().showMessage(f"Saved {p}", 8000)

    # ========================================================================= 6 MAPS
    def build_maps(self):
        sc, lay = self.page_shell()
        c = Card("Maps (needs geopandas)")
        r = QHBoxLayout()
        r.addWidget(btn("Load boundary file (zip shapefile / GeoJSON) ...", "primary", self.load_boundary))
        self.lbl_bnd = QLabel("No boundary loaded")
        r.addWidget(self.lbl_bnd, 1)
        c.lay.addLayout(r)
        g = QGridLayout()
        self.cb_gkey, self.cb_dlvl, self.cb_var, self.cb_myear = QComboBox(), QComboBox(), QComboBox(), QComboBox()
        for i, (lab, w) in enumerate([("Boundary join column", self.cb_gkey), ("Data level to join", self.cb_dlvl),
                                      ("Variable", self.cb_var), ("Year", self.cb_myear)]):
            g.addWidget(QLabel(lab), 0, i)
            g.addWidget(w, 1, i)
        c.lay.addLayout(g)
        c.lay.addWidget(btn("Draw map", "primary", self.draw_map))
        lay.addWidget(c)
        self.lbl_match = QLabel("")
        lay.addWidget(self.lbl_match)
        self.cv_map = MplCanvas(8, 7)
        self.cv_map.setMinimumHeight(560)
        lay.addWidget(self.cv_map)
        lay.addStretch(1)
        return sc

    def load_boundary(self):
        if not self.P:
            return self.warn("Run preparation first (page 2).")
        p, _ = QFileDialog.getOpenFileName(self, "Boundary", "", "Boundaries (*.zip *.geojson *.json *.gpkg *.shp)")
        if not p:
            return
        try:
            import geopandas as gpd
            self.gdf = gpd.read_file(f"zip://{p}" if p.lower().endswith(".zip") else p)
        except ImportError:
            return self.warn("geopandas is not installed:  pip install geopandas")
        except Exception as e:
            return self.warn(f"Could not read boundary: {e}")
        P, cf = self.P, self.P["cf"]
        self.lbl_bnd.setText(f"{os.path.basename(p)} ({len(self.gdf)} polygons)")
        fill_combo(self.cb_gkey, [c for c in self.gdf.columns if c != "geometry"])
        fill_combo(self.cb_dlvl, list(cf["levels"]))
        vars_ = ([] if self.final is None else ["FINAL predicted yield", "Model ensemble"]) + \
                [c for c in P["allf"] + [cf["yld"]] if c in P["df"]]
        fill_combo(self.cb_var, vars_)
        fill_combo(self.cb_myear, sorted(P["df"][cf["year"]].unique().tolist()))
        self.cb_myear.setCurrentIndex(self.cb_myear.count() - 1)
        self.refresh_home()

    def draw_map(self):
        if self.gdf is None:
            return self.warn("Load a boundary file first.")
        P, cf, al = self.P, self.P["cf"], self.aliases()
        lvl, var, yr = self.cb_dlvl.currentText(), self.cb_var.currentText(), int(self.cb_myear.currentText())
        dkey, gkey = cf["levels"][lvl], self.cb_gkey.currentText()
        if var in ("FINAL predicted yield", "Model ensemble"):
            if self.final is None:
                return self.warn("Compute the final yield first (page 5).")
            src = self.final
        else:
            src = P["df"]
        dd = src[src[cf["year"]] == yr].groupby(dkey)[var].mean().reset_index()
        dd["_k"] = dd[dkey].apply(lambda s: yc.norm_name(s, al))
        g = self.gdf.copy()
        g["_k"] = g[gkey].apply(lambda s: yc.norm_name(s, al))
        m = g.merge(dd[["_k", var]], on="_k", how="left")
        self.lbl_match.setText(f"Matched {int(m[var].notna().sum())} of {len(g)} polygons "
                               "(add old/new spellings in the name-change table if few match).")
        fig = self.cv_map.fig
        fig.clear()
        ax = fig.add_subplot(111)
        m.plot(column=var, cmap="RdYlGn", legend=True, ax=ax, edgecolor="grey", linewidth=0.2,
               missing_kwds=dict(color="lightgrey"))
        ax.set_axis_off()
        ax.set_title(f"{var} - {yr}")
        self.cv_map.draw()


def main():
    multiprocessing.freeze_support()
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    app = QApplication(sys.argv)
    app.setStyleSheet(QSS)
    app.setFont(QFont("Segoe UI", 10))
    win = Portal()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
