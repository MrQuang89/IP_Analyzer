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
                               QVBoxLayout, QWidget, QDoubleSpinBox, QFormLayout, QComboBox)

from .. import analyzer, recio, signals
from ..classify import FAMILY_NAMES
from ..report import eng, text_report
from . import plots
from .generator_dialog import GeneratorDialog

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
        for text, slot in (("Sinh tín hiệu giả lập…", self.generate), ("Sinh bộ dữ liệu mẫu vào thư mục…", self.make_dataset),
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
            self.rr = analyzer.analyze_record(self.x, fs, self.meta)
        finally:
            QApplication.restoreOverrideCursor()
        rr = self.rr
        self.setWindowTitle(f"{APP} – {os.path.basename(str(self.path))}")
        plots.plot_train(self.tab_train.fig, self.x, fs, rr)
        self.tab_train.redraw()
        self.sp.blockSignals(True)
        self.sp.setMaximum(max(1, len(rr.pulses)))
        self.sp.setValue(1)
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
                rr = analyzer.analyze_record(x, meta["fs"], meta)
            except Exception as e:  # noqa: BLE001
                continue
            truth = meta.get("truth", {}).get("family", "?")
            good = [q.family == truth for q in rr.pulses]
            res = "ĐÚNG" if good and all(good) else ("—" if truth == "?" else "SAI")
            ok += res == "ĐÚNG"
            r = self.batch.rowCount()
            self.batch.insertRow(r)
            for c, v in enumerate([os.path.basename(p), truth, rr.family, rr.name,
                                   f"{sum(good)}/{len(good)}", res]):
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
