"""Hộp thoại trộn nhiễu vào bản ghi sạch đang mở."""
from __future__ import annotations

from PySide6.QtWidgets import QDialog, QDialogButtonBox, QLabel, QScrollArea, QSpinBox, QFormLayout, QVBoxLayout, QWidget

from .impairments_widget import ImpairmentsWidget


class DegradeDialog(QDialog):
    def __init__(self, parent=None, title="bản ghi hiện tại"):
        super().__init__(parent)
        self.setWindowTitle("Trộn nhiễu vào dữ liệu sạch")
        self.resize(480, 680)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(f"Nguồn: {title}\nNhiễu được cộng vào tín hiệu đang có (tính theo công suất xung đo được)."))
        self.imp = ImpairmentsWidget(default_snr=10.0, snr_on=True)
        self.imp.hide_adc_drive()
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setWidget(self.imp)
        lay.addWidget(sc)
        w = QWidget()
        f = QFormLayout(w)
        self.seed = QSpinBox()
        self.seed.setRange(0, 10 ** 6)
        self.seed.setValue(1)
        f.addRow("Hạt giống ngẫu nhiên", self.seed)
        lay.addWidget(w)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
