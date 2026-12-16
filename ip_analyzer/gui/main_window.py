"""Cửa sổ chính của IP Analyzer (PySide6 + matplotlib)."""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as Canvas, NavigationToolbar2QT as NavBar
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QFont
from PySide6.QtWidgets import (QApplication, QDockWidget, QFileDialog, QHBoxLayout, QLabel, QListWidget,
                               QListWidgetItem, QMainWindow, QMessageBox, QPlainTextEdit, QProgressDialog,
                               QPushButton, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget,
                               QVBoxLayout, QWidget, QDoubleSpinBox, QFormLayout, QComboBox, QCheckBox, QGroupBox,
                               QScrollArea)

from .. import analyzer, recio, signals
from ..classify import FAMILY_NAMES, Options
from ..report import eng, text_report
from . import plots
from .generator_dialog import GeneratorDialog
from .degrade_dialog import DegradeDialog

APP = "IP Analyzer – Phân tích điều chế nội xung radar"


class PlotTab(QWidget):
    def __init__(self):
        super().__init__()
        self.fig = Figure(figsize=(8, 6), dpi=100)
        self.canvas = Canvas(self.fig)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(NavBar(self.canvas, self))
        lay.addWidget(self.canvas)

    def redraw(self):
        self.canvas.draw_idle()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP)
        self.resize(1280, 800)
        self.x = None
        self.meta = {}
        self.rr = None
        self.path = None
        self._build_ui()
        self.statusBar().showMessage("Sẵn sàng. Mở file .bin/.npy hoặc dùng Công cụ ▸ Sinh tín hiệu.")

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        mb = self.menuBar()
        m = mb.addMenu("&Tệp")
        for text, slot, key in (("Mở bản ghi…", self.open_file, "Ctrl+O"),
                                ("Mở thư mục dữ liệu…", self.open_folder, "Ctrl+D"),
                                ("Xuất báo cáo (JSON/TXT)…", self.export_report, "Ctrl+S"),
                                ("Thoát", self.close, "Ctrl+Q")):
            a = QAction(text, self)
            a.setShortcut(key)
            a.triggered.connect(slot)
            m.addAction(a)
        t = mb.addMenu("&Công cụ")
        for text, slot in (("Sinh tín hiệu giả lập…", self.generate), ("Trộn nhiễu vào bản ghi đang mở…", self.degrade), ("Sinh bộ dữ liệu mẫu vào thư mục…", self.make_dataset),
                           ("Đánh giá hàng loạt thư mục hiện tại", self.run_batch)):
            a = QAction(text, self)
            a.triggered.connect(slot)
            t.addAction(a)
        h = mb.addMenu("&Trợ giúp")
        a = QAction("Giới thiệu", self)
        a.triggered.connect(self.about)
        h.addAction(a)

        # dock trái: danh sách file + tham số thô
        dock = QDockWidget("Bản ghi", self)
        dock.setFeatures(QDockWidget.DockWidgetMovable)
        w = QWidget()
        lay = QVBoxLayout(w)
        self.list = QListWidget()
        self.list.itemActivated.connect(lambda it: self.load(it.data(Qt.UserRole)))
        self.list.itemClicked.connect(lambda it: self.load(it.data(Qt.UserRole)))
        lay.addWidget(self.list)
        form = QFormLayout()
        self.raw_fs = QDoubleSpinBox(); self.raw_fs.setRange(0.001, 10000); self.raw_fs.setValue(100); self.raw_fs.setSuffix(" MHz")
        self.raw_fmt = QComboBox(); self.raw_fmt.addItems(["iq_int16", "real_int16"])
        self.raw_if = QDoubleSpinBox(); self.raw_if.setRange(0, 5000); self.raw_if.setValue(25); self.raw_if.setSuffix(" MHz")
        form.addRow("fs (khi thiếu .json)", self.raw_fs)
        form.addRow("Định dạng", self.raw_fmt)
        form.addRow("f_IF (real)", self.raw_if)
        lay.addLayout(form)
        b = QPushButton("Phân tích lại")
        b.clicked.connect(self.analyze)
        lay.addWidget(b)
        dock.setWidget(w)
        self.addDockWidget(Qt.LeftDockWidgetArea, dock)

        self._build_manual_dock()
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)
        self.tab_train = PlotTab()
        self.tabs.addTab(self.tab_train, "1. Chuỗi xung")
        # tab nội xung
        wrap = QWidget()
        v = QVBoxLayout(wrap)
        top = QHBoxLayout()
        top.addWidget(QLabel("Xung số:"))
        self.sp = QSpinBox(); self.sp.setMinimum(1)
        self.sp.valueChanged.connect(self.refresh_pulse)
        top.addWidget(self.sp)
        self.lbl_class = QLabel("—")
        f = QFont(); f.setBold(True); f.setPointSize(12)
        self.lbl_class.setFont(f)
        top.addWidget(self.lbl_class, 1)
        v.addLayout(top)
        self.tab_pulse = PlotTab()
        v.addWidget(self.tab_pulse, 1)
        self.tabs.addTab(wrap, "2. Nội xung")
        self.tab_spec = PlotTab()
        self.tabs.addTab(self.tab_spec, "3. Phổ & nén xung")
        # kết quả
        res = QSplitter(Qt.Vertical)
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Tham số", "Giá trị"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setColumnWidth(0, 360)
        self.report = QPlainTextEdit(); self.report.setReadOnly(True)
        self.report.setFont(QFont("Monospace", 9))
        res.addWidget(self.table)
        res.addWidget(self.report)
        self.tabs.addTab(res, "4. Kết quả")
        # batch
        self.batch = QTableWidget(0, 6)
        self.batch.setHorizontalHeaderLabels(["Bản ghi", "Thật", "Phân loại", "Chi tiết", "Xung đúng", "Kết quả"])
        self.batch.horizontalHeader().setStretchLastSection(True)
        self.batch.setColumnWidth(0, 230)
        self.batch.setColumnWidth(3, 300)
        self.tabs.addTab(self.batch, "5. Đánh giá hàng loạt")

    # ------------------------------------------------------------------ chế độ thủ công
    FAMILIES = [("AUTO", "Tự động (cây quyết định)")] + [(k, v) for k, v in FAMILY_NAMES.items() if k != "UNKNOWN"]

    def _dsb(self, v, lo, hi, dec=2, suffix="", step=None, tip=""):
        w = QDoubleSpinBox()
        w.setDecimals(dec)
        w.setRange(lo, hi)
        w.setValue(v)
        w.setSuffix(suffix)
        if step:
            w.setSingleStep(step)
        w.setToolTip(tip)
        w.valueChanged.connect(self._manual_changed)
        return w

    def _isb(self, v, lo, hi, tip=""):
        w = QSpinBox()
        w.setRange(lo, hi)
        w.setValue(v)
        w.setToolTip(tip)
        w.valueChanged.connect(self._manual_changed)
        return w

    def _build_manual_dock(self):
        dock = QDockWidget("Phân tích thủ công", self)
        dock.setFeatures(QDockWidget.DockWidgetMovable)
        self.manual_dock = dock
        outer = QWidget()
        ol = QVBoxLayout(outer)
        self.chk_manual = QCheckBox("Bật chế độ phân tích thủ công")
        self.chk_manual.toggled.connect(self._manual_toggled)
        ol.addWidget(self.chk_manual)
        self.box = QWidget()
        bl = QVBoxLayout(self.box)
        bl.setContentsMargins(0, 0, 0, 0)
        d = Options()
        # --- loại tín hiệu
        g = QGroupBox("Loại tín hiệu (ép bộ ước lượng)")
        f = QFormLayout(g)
        self.cb_family = QComboBox()
        for k, v in self.FAMILIES:
            self.cb_family.addItem(v, k)
        self.cb_family.setToolTip("Chọn dạng điều chế để ép phần mềm tính tham số theo dạng đó, bỏ qua cây quyết định.")
        self.cb_family.currentIndexChanged.connect(self._manual_changed)
        f.addRow(self.cb_family)
        bl.addWidget(g)
        # --- tiền xử lý
        g = QGroupBox("Tiền xử lý / đo f(t)")
        f = QFormLayout(g)
        self.cb_band = QComboBox()
        self.cb_band.addItems(["Tự động", "Thủ công", "Tắt lọc"])
        self.cb_band.currentIndexChanged.connect(self._manual_changed)
        self.cb_band.setToolTip("Lọc thông dải quanh phổ xung để tăng SNR trước khi đo tần số/pha.")
        self.sp_flo = self._dsb(-5, -500, 500, 2, " MHz", 0.5, "Biên dưới của băng lọc (so với tâm số hóa)")
        self.sp_fhi = self._dsb(5, -500, 500, 2, " MHz", 0.5, "Biên trên của băng lọc")
        self.btn_band = QPushButton("Lấy băng từ xung hiện tại")
        self.btn_band.clicked.connect(self._take_band)
        self.sp_med = self._isb(d.med, 1, 101, "Cửa sổ trung vị cho f(t) (lẻ). Lớn → phẳng hơn, che bước nhảy ngắn.")
        self.sp_avg = self._isb(d.avg, 1, 101, "Cửa sổ trung bình trượt cho f(t).")
        self.sp_trim = self._dsb(d.trim * 100, 0, 30, 1, " %", 1, "Cắt hai đầu xung khi đo (loại hiệu ứng sườn).")
        self.sp_det = self._dsb(d.det_frac, 0.02, 0.9, 2, "", 0.02, "Ngưỡng phát hiện xung = nền + hệ số × (đỉnh − nền).")
        for lab, w in (("Băng lọc", self.cb_band), ("f thấp", self.sp_flo), ("f cao", self.sp_fhi), ("", self.btn_band),
                       ("Trung vị f(t)", self.sp_med), ("Trung bình f(t)", self.sp_avg), ("Cắt đầu/cuối", self.sp_trim),
                       ("Ngưỡng phát hiện xung", self.sp_det)):
            f.addRow(lab, w)
        bl.addWidget(g)
        # --- điều tần
        self.g_fm = QGroupBox("Điều tần (LFM / NLFM / SFM / FSK)")
        f = QFormLayout(self.g_fm)
        self.sp_ratio = self._dsb(d.fm_ratio, 0.05, 1.0, 2, "", 0.05, "R/B_h trên ngưỡng này → coi là điều tần (chỉ khi để chế độ Tự động).")
        self.sp_lin = self._dsb(d.lin_thr * 100, 0.1, 20, 2, " %", 0.25, "Phi tuyến (rms/B) dưới ngưỡng → LFM, trên → NLFM.")
        self.sp_prom = self._dsb(d.ext_prom, 0.05, 0.9, 2, "", 0.05, "Độ nổi cực trị (× B) để tính là một đỉnh/đáy của SFM.")
        self.sp_lv = self._isb(0, 0, 16, "Ép số mức tần số FSK (0 = tự động từ histogram).")
        self.sp_empty = self._dsb(d.fsk_empty, 0.005, 0.5, 3, "", 0.01, "Bin histogram coi là rỗng nếu thấp hơn tỉ lệ này × bin cao nhất.")
        for lab, w in (("Ngưỡng R/B_h", self.sp_ratio), ("Ngưỡng phi tuyến (LFM↔NLFM)", self.sp_lin),
                       ("Độ nổi cực trị (SFM)", self.sp_prom), ("Số mức FSK (0=tự động)", self.sp_lv),
                       ("Ngưỡng bin rỗng (FSK)", self.sp_empty)):
            f.addRow(lab, w)
        bl.addWidget(self.g_fm)
        # --- điều pha
        self.g_pm = QGroupBox("Điều pha (BPSK / QPSK / đa pha)")
        f = QFormLayout(self.g_pm)
        self.sp_jump = self._dsb(d.jump_thr, 0.1, 3.1, 2, " rad", 0.1, "Bước nhảy pha tối thiểu để tính là biên chip.")
        self.sp_chip = self._dsb(0, 0, 1000, 3, " µs", 0.1, "Ép độ rộng chip (0 = tự dò).")
        self.cb_m = QComboBox()
        self.cb_m.addItems(["Tự động", "2", "4", "8", "16"])
        self.cb_m.currentIndexChanged.connect(self._manual_changed)
        self.cb_m.setToolTip("Ép số mức pha M của mạng pha.")
        for lab, w in (("Ngưỡng nhảy pha", self.sp_jump), ("Độ rộng chip (0=tự động)", self.sp_chip),
                       ("Số mức pha M", self.cb_m)):
            f.addRow(lab, w)
        bl.addWidget(self.g_pm)
        # --- nút
        row = QHBoxLayout()
        self.chk_live = QCheckBox("Tự áp dụng")
        self.chk_live.setChecked(True)
        btn = QPushButton("Áp dụng")
        btn.clicked.connect(self.analyze)
        rst = QPushButton("Mặc định")
        rst.clicked.connect(self.reset_manual)
        row.addWidget(self.chk_live)
        row.addWidget(btn)
        row.addWidget(rst)
        bl.addLayout(row)
        self.lbl_hint = QLabel("")
        self.lbl_hint.setWordWrap(True)
        bl.addWidget(self.lbl_hint)
        bl.addStretch(1)
        ol.addWidget(self.box)
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setWidget(outer)
        sc.setMinimumWidth(300)
        dock.setWidget(sc)
        self.addDockWidget(Qt.RightDockWidgetArea, dock)
        self.box.setEnabled(False)
        self._update_visibility()

    HINTS = {
        "AUTO": "Cây quyết định tự chọn dạng. Chỉnh các ngưỡng để thử độ nhạy.",
        "CW": "Không điều chế: chỉ đo tần số sóng mang và băng thông.",
        "LFM": "Ép LFM: tham số k, B, B·τ từ hồi quy tuyến tính của f(t). Chỉnh trung vị/trung bình/cắt đầu cuối để giảm nhiễu.",
        "NLFM": "Ép NLFM: đo B, độ phi tuyến, tỉ số độ dốc đầu/giữa.",
        "SFM": "Ép SFM: tìm f_m bằng FFT của f(t), Δf và β bằng bình phương tối thiểu. Dùng 'Độ nổi cực trị' khi ở tự động.",
        "FSK": "Ép FSK: đặt số mức (k-means) nếu histogram không tách được; điều chỉnh ngưỡng bin rỗng.",
        "BPSK": "Ép BPSK (M=2): giải mã mã ±1. Chỉnh ngưỡng nhảy pha / độ rộng chip nếu dò chip sai.",
        "QPSK": "Ép QPSK (M=4): xuất chuỗi pha ×π/2.",
        "FRANK_P1": "Ép Frank/P1: N = √(số chip); phân biệt Frank/P1 qua nhóm đầu.",
        "P3_P4": "Ép P3/P4: đo độ cong pha giữa các chip.",
    }

    def _update_visibility(self):
        fam = self.cb_family.currentData()
        fm_on = fam in ("AUTO", "LFM", "NLFM", "SFM", "FSK")
        pm_on = fam in ("AUTO", "CW", "BPSK", "QPSK", "FRANK_P1", "P3_P4")
        self.g_fm.setEnabled(fm_on)
        self.g_pm.setEnabled(pm_on)
        self.sp_ratio.setEnabled(fam == "AUTO")
        self.sp_lin.setEnabled(fam in ("AUTO", "LFM", "NLFM"))
        self.sp_prom.setEnabled(fam in ("AUTO", "LFM", "NLFM", "SFM"))
        self.sp_lv.setEnabled(fam in ("AUTO", "FSK"))
        self.sp_empty.setEnabled(fam in ("AUTO", "FSK"))
        manual_band = self.cb_band.currentIndex() == 1
        self.sp_flo.setEnabled(manual_band)
        self.sp_fhi.setEnabled(manual_band)
        self.btn_band.setEnabled(manual_band)
        self.lbl_hint.setText(self.HINTS.get(fam, ""))

    def _manual_toggled(self, on):
        self.box.setEnabled(on)
        self.analyze()

    def _manual_changed(self, *_):
        self._update_visibility()
        if self.chk_manual.isChecked() and self.chk_live.isChecked():
            self.analyze()

    def options(self) -> Options:
        if not self.chk_manual.isChecked():
            return Options()
        m = [0, 2, 4, 8, 16][self.cb_m.currentIndex()]
        return Options(
            family=self.cb_family.currentData(),
            band_mode=["auto", "manual", "off"][self.cb_band.currentIndex()],
            f_lo=self.sp_flo.value() * 1e6, f_hi=self.sp_fhi.value() * 1e6,
            med=self.sp_med.value(), avg=self.sp_avg.value(), trim=self.sp_trim.value() / 100,
            det_frac=self.sp_det.value(), fm_ratio=self.sp_ratio.value(),
            lin_thr=self.sp_lin.value() / 100, ext_prom=self.sp_prom.value(),
            fsk_levels=self.sp_lv.value(), fsk_empty=self.sp_empty.value(),
            jump_thr=self.sp_jump.value(), chip=self.sp_chip.value() * 1e-6, mpsk=m)

    def _take_band(self):
        if self.rr and self.rr.pulses:
            ob = self.rr.pulses[self.sp.value() - 1].band
            for w, v in ((self.sp_flo, ob["f_lo"]), (self.sp_fhi, ob["f_hi"])):
                w.blockSignals(True)
                w.setValue(v / 1e6)
                w.blockSignals(False)
            self._manual_changed()

    def reset_manual(self):
        d = Options()
        widgets = [self.cb_family, self.cb_band, self.sp_flo, self.sp_fhi, self.sp_med, self.sp_avg, self.sp_trim,
                   self.sp_det, self.sp_ratio, self.sp_lin, self.sp_prom, self.sp_lv, self.sp_empty,
                   self.sp_jump, self.sp_chip, self.cb_m]
        for w in widgets:
            w.blockSignals(True)
        self.cb_family.setCurrentIndex(0)
        self.cb_band.setCurrentIndex(0)
        self.cb_m.setCurrentIndex(0)
        for w, v in ((self.sp_flo, -5), (self.sp_fhi, 5), (self.sp_med, d.med), (self.sp_avg, d.avg),
                     (self.sp_trim, d.trim * 100), (self.sp_det, d.det_frac), (self.sp_ratio, d.fm_ratio),
                     (self.sp_lin, d.lin_thr * 100), (self.sp_prom, d.ext_prom), (self.sp_lv, 0),
                     (self.sp_empty, d.fsk_empty), (self.sp_jump, d.jump_thr), (self.sp_chip, 0)):
            w.setValue(v)
        for w in widgets:
            w.blockSignals(False)
        self._manual_changed()

    # ------------------------------------------------------------------ file
    def open_folder(self, folder=None):
        folder = folder or QFileDialog.getExistingDirectory(self, "Chọn thư mục dữ liệu", self._default_dir())
        if not folder:
            return
        self.folder = folder
        self.list.clear()
        for p in sorted(glob.glob(os.path.join(folder, "*.bin")) + glob.glob(os.path.join(folder, "*.npy"))):
            it = QListWidgetItem(os.path.basename(p))
            it.setData(Qt.UserRole, p)
            self.list.addItem(it)
        self.statusBar().showMessage(f"{self.list.count()} bản ghi trong {folder}")

    def _default_dir(self):
        d = os.path.join(os.getcwd(), "data")
        return d if os.path.isdir(d) else os.getcwd()

    def open_file(self):
        p, _ = QFileDialog.getOpenFileName(self, "Mở bản ghi", self._default_dir(), "Bản ghi (*.bin *.npy)")
        if p:
            self.load(p)

    def load(self, path):
        try:
            kw = {}
            if not os.path.exists(os.path.splitext(path)[0] + ".json") and not path.endswith(".npy"):
                kw = dict(fs=self.raw_fs.value() * 1e6, fmt=self.raw_fmt.currentText(),
                          if_freq=self.raw_if.value() * 1e6)
            elif path.endswith(".npy"):
                kw = dict(fs=self.raw_fs.value() * 1e6)
            self.x, self.meta = recio.load_record(path, **kw)
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "Lỗi đọc file", str(e))
            return
        self.path = path
        self._keep_pulse = False
        self.analyze()

    def load_arrays(self, x, meta, title):
        self.x, self.meta, self.path = x, meta, title
        self.analyze()

    # ------------------------------------------------------------------ analyze
    def analyze(self):
        if self.x is None:
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            fs = self.meta["fs"]
            self.rr = analyzer.analyze_record(self.x, fs, self.meta, self.options())
        finally:
            QApplication.restoreOverrideCursor()
        rr = self.rr
        keep = self.sp.value() if getattr(self, '_keep_pulse', False) else 1
        self._keep_pulse = True
        self.setWindowTitle(f"{APP} – {os.path.basename(str(self.path))}")
        plots.plot_train(self.tab_train.fig, self.x, fs, rr)
        self.tab_train.redraw()
        self.sp.blockSignals(True)
        self.sp.setMaximum(max(1, len(rr.pulses)))
        self.sp.setValue(min(keep, self.sp.maximum()))
        self.sp.blockSignals(False)
        self.report.setPlainText(text_report(rr))
        self.refresh_pulse()
        truth = self.meta.get("truth", {}).get("mod")
        msg = f"{len(rr.pulses)} xung – {rr.name or 'không phát hiện xung'}"
        if truth:
            msg += f"   (nhãn thật: {truth})"
        self.statusBar().showMessage(msg)

    def refresh_pulse(self):
        rr = self.rr
        if not rr or not rr.pulses:
            self.lbl_class.setText("Không phát hiện xung")
            return
        pr = rr.pulses[self.sp.value() - 1]
        fs = self.meta["fs"]
        self.lbl_class.setText(f"{pr.name}   (tin cậy {pr.confidence:.2f})")
        plots.plot_pulse(self.tab_pulse.fig, self.x, fs, pr)
        self.tab_pulse.redraw()
        plots.plot_spectrum(self.tab_spec.fig, self.x, fs, pr)
        self.tab_spec.redraw()
        rows = [(k, eng(v, u)) for k, (v, u) in pr.params.items() if not k.startswith("_")]
        rows.insert(0, ("Dạng điều chế", FAMILY_NAMES.get(pr.family, pr.family)))
        if rr.pri_stats:
            rows.append(("PRI trung bình / kiểu", f"{eng(rr.pri_stats['mean'], 's')} – {rr.pri_stats['kind']}"))
        rows += [("Ghi chú", n) for n in pr.notes]
        self.table.setRowCount(len(rows))
        for i, (k, v) in enumerate(rows):
            self.table.setItem(i, 0, QTableWidgetItem(k))
            self.table.setItem(i, 1, QTableWidgetItem(str(v)))

    # ------------------------------------------------------------------ tools
    def generate(self):
        d = GeneratorDialog(self)
        if d.exec():
            kw = d.kwargs()
            smp, meta = signals.make_record(**kw)
            save = QMessageBox.question(self, "Lưu file?", "Lưu bản ghi vừa sinh ra đĩa (.bin + .json)?")
            if save == QMessageBox.Yes:
                p, _ = QFileDialog.getSaveFileName(self, "Lưu bản ghi", f"{kw['mod']}.bin", "Bản ghi (*.bin)")
                if p:
                    recio.save_record(p, smp, meta)
                    self.load(p)
                    return
            full = float(2 ** (meta["adc_bits"] - 1))
            if meta["format"] == "iq_int16":
                x = (smp[:, 0] + 1j * smp[:, 1]) / full
            else:
                import tempfile
                tmp = os.path.join(tempfile.gettempdir(), "_ipa_tmp")
                recio.save_record(tmp, smp, meta)
                x, meta = recio.load_record(tmp + ".bin")
            self.load_arrays(x, meta, f"{kw['mod']} (bộ nhớ)")

    def degrade(self):
        if self.x is None:
            QMessageBox.information(self, "Trộn nhiễu", "Hãy mở một bản ghi (nên là dữ liệu sạch) trước.")
            return
        d = DegradeDialog(self, os.path.basename(str(self.path)))
        if not d.exec():
            return
        from ..impairments import Impairments, degrade_record, quantize_iq
        imp = d.imp.value()
        x = degrade_record(self.x, self.meta["fs"], imp, seed=d.seed.value())
        meta = dict(self.meta)
        meta.update(format="iq_float", impairments=imp.to_dict(), clean=False,
                    source=os.path.basename(str(self.path)), snr_db=imp.snr_db)
        title = f"{os.path.splitext(os.path.basename(str(self.path)))[0]} + nhiễu"
        if QMessageBox.question(self, "Lưu file?", "Lưu bản ghi đã trộn nhiễu (.bin + .json, IQ 12 bit)?") == QMessageBox.Yes:
            p, _ = QFileDialog.getSaveFileName(self, "Lưu bản ghi", f"{title.replace(' + ', '_')}.bin", "Bản ghi (*.bin)")
            if p:
                m2 = {**meta, "format": "iq_int16", "adc_bits": 12, "if_freq": 0.0}
                recio.save_record(p, quantize_iq(x, 12), m2)
                self.load(p)
                return
        self.load_arrays(x, meta, title)

    def make_dataset(self):
        folder = QFileDialog.getExistingDirectory(self, "Chọn thư mục đích cho bộ dữ liệu mẫu", self._default_dir())
        if not folder:
            return
        from ..cli import generate_dataset
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            n = generate_dataset(folder, verbose=False)
        finally:
            QApplication.restoreOverrideCursor()
        self.open_folder(folder)
        QMessageBox.information(self, "Hoàn tất", f"Đã sinh {n} bản ghi vào\n{folder}")

    def run_batch(self):
        n = self.list.count()
        if n == 0:
            QMessageBox.information(self, "Đánh giá hàng loạt", "Hãy mở một thư mục dữ liệu trước.")
            return
        prog = QProgressDialog("Đang phân tích…", "Hủy", 0, n, self)
        prog.setWindowModality(Qt.WindowModal)
        self.batch.setRowCount(0)
        ok = 0
        for i in range(n):
            prog.setValue(i)
            if prog.wasCanceled():
                break
            p = self.list.item(i).data(Qt.UserRole)
            try:
                x, meta = recio.load_record(p)
                rr = analyzer.analyze_record(x, meta["fs"], meta)   # luôn dùng chế độ tự động
            except Exception as e:  # noqa: BLE001
                continue
            truth = meta.get("truth", {}).get("family", "?")
            ok_n, n_truth, extra = analyzer.score_against_truth(rr, meta)
            res = "ĐÚNG" if ok_n == n_truth > 0 else ("—" if truth == "?" else "SAI")
            ok += res == "ĐÚNG"
            good = [True] * ok_n + [False] * (n_truth - ok_n)
            r = self.batch.rowCount()
            self.batch.insertRow(r)
            for c, v in enumerate([os.path.basename(p), truth, rr.family, rr.name,
                                   f"{ok_n}/{n_truth}" + (f" (+{extra} lạ)" if extra else ""), res]):
                it = QTableWidgetItem(v)
                if res == "SAI":
                    it.setForeground(Qt.red)
                self.batch.setItem(r, c, it)
            QApplication.processEvents()
        prog.setValue(n)
        self.tabs.setCurrentIndex(4)
        self.statusBar().showMessage(f"Đánh giá xong: {ok}/{self.batch.rowCount()} bản ghi đúng hoàn toàn")

    def export_report(self):
        if not self.rr:
            return
        p, flt = QFileDialog.getSaveFileName(self, "Xuất báo cáo", "bao_cao.json", "JSON (*.json);;Văn bản (*.txt)")
        if not p:
            return
        with open(p, "w", encoding="utf-8") as f:
            f.write(analyzer.to_json(self.rr) if p.endswith(".json") else text_report(self.rr))
        self.statusBar().showMessage(f"Đã xuất {p}")

    def about(self):
        QMessageBox.about(self, "IP Analyzer",
                          "IP Analyzer – phân tích điều chế nội xung (MOP) cho tín hiệu radar số hóa.\n\n"
                          "Phân loại: CW, LFM, NLFM, SFM, FSK/Costas, BPSK (Barker/m-seq), QPSK, "
                          "Frank/P1, P3/P4.\nTài liệu: docs/Thiet_ke_phan_mem.md")


def run():
    app = QApplication.instance() or QApplication(sys.argv)
    w = MainWindow()
    d = os.path.join(os.getcwd(), "data")
    if os.path.isdir(d):
        w.open_folder(d)
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(run())
