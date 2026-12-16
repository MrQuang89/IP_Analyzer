"""Hộp thoại sinh tín hiệu giả lập."""
from __future__ import annotations

from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
                               QSpinBox, QCheckBox)

from .. import signals


class GeneratorDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Sinh tín hiệu radar giả lập")
        f = QFormLayout(self)
        self.mod = QComboBox()
        for k, (name, _) in signals.MOD_INFO.items():
            self.mod.addItem(f"{name}  [{k}]", k)
        self.fs = self._dsb(100, 10, 2000, " MHz")
        self.pw = self._dsb(10, 1, 200, " µs")
        self.pri = self._dsb(50, 5, 2000, " µs")
        self.bw = self._dsb(15, 1, 45, " MHz")
        self.foff = self._dsb(2, -40, 40, " MHz")
        self.snr = self._dsb(15, 0, 50, " dB")
        self.n = QSpinBox(); self.n.setRange(1, 64); self.n.setValue(6)
        self.bits = QSpinBox(); self.bits.setRange(6, 16); self.bits.setValue(12)
        self.seed = QSpinBox(); self.seed.setRange(0, 10 ** 6); self.seed.setValue(1)
        self.real = QCheckBox("Trung tần thực (real IF, fs/4)")
        for lab, w in (("Dạng điều chế", self.mod), ("Tần số lấy mẫu fs", self.fs),
                       ("Độ rộng xung PW", self.pw), ("Chu kỳ lặp PRI", self.pri),
                       ("Băng thông / độ lệch tần B", self.bw), ("Lệch tần sóng mang", self.foff),
                       ("SNR mỗi mẫu", self.snr), ("Số xung", self.n), ("Số bit ADC", self.bits),
                       ("Hạt giống ngẫu nhiên", self.seed), ("", self.real)):
            f.addRow(lab, w)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    @staticmethod
    def _dsb(v, lo, hi, suffix):
        w = QDoubleSpinBox()
        w.setRange(lo, hi)
        w.setValue(v)
        w.setSuffix(suffix)
        w.setDecimals(2)
        return w

    def kwargs(self):
        return dict(mod=self.mod.currentData(), fs=self.fs.value() * 1e6, pw=self.pw.value() * 1e-6,
                    pri=self.pri.value() * 1e-6, bw=self.bw.value() * 1e6, f_off=self.foff.value() * 1e6,
                    snr_db=self.snr.value(), n_pulses=self.n.value(), adc_bits=self.bits.value(),
                    seed=self.seed.value(), fmt="real" if self.real.isChecked() else "iq")
