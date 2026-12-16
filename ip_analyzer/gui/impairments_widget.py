"""Khung chọn nhiễu / tạp nhiễu / méo (dùng trong hộp thoại sinh tín hiệu và trộn nhiễu)."""
from __future__ import annotations

from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QVBoxLayout, QWidget,
                               QLabel)

from .. import signals
from ..impairments import Impairments


def _dsb(v, lo, hi, suffix="", dec=2, step=None):
    w = QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(dec)
    w.setValue(v)
    w.setSuffix(suffix)
    if step:
        w.setSingleStep(step)
    return w


class _Group(QGroupBox):
    """Nhóm có ô tích bật/tắt; các ô nhập bên trong chỉ sáng khi được bật."""

    def __init__(self, title, rows, tip="", checked=False):
        super().__init__(title)
        self.setCheckable(True)
        self.setChecked(checked)
        self.setToolTip(tip)
        f = QFormLayout(self)
        for lab, w in rows:
            f.addRow(lab, w)


class ImpairmentsWidget(QWidget):
    def __init__(self, parent=None, default_snr=15.0, snr_on=True):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        hint = QLabel("Bỏ chọn tất cả = dữ liệu SẠCH. SNR/SIR/INR tính theo công suất tín hiệu trong xung.")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        # nhiễu nền
        self.snr = _dsb(default_snr, -10, 60, " dB", 1, 1)
        self.color = QComboBox()
        self.color.addItem("Trắng (AWGN)", "white")
        self.color.addItem("Hồng 1/f", "pink")
        self.color.addItem("Thông thấp (có giới hạn băng)", "lowpass")
        self.nbw = _dsb(20, 0.5, 200, " MHz")
        self.g_awgn = _Group("Nhiễu nền", [("SNR / mẫu", self.snr), ("Kiểu phổ", self.color),
                                            ("Băng thông (thông thấp)", self.nbw)],
                             "Nhiễu Gauss phức cộng vào toàn bản ghi.", snr_on)
        # đơn tần
        self.t_sir = _dsb(10, -20, 60, " dB", 1, 1)
        self.t_f = _dsb(20, -500, 500, " MHz")
        self.g_tone = _Group("Nhiễu đơn tần (CW liên tục)", [("SIR", self.t_sir), ("Tần số", self.t_f)],
                             "Sóng mang liên tục lọt vào băng thu (vd. đài phát, nhiễu ký sinh).")
        # băng hẹp
        self.n_sir = _dsb(12, -20, 60, " dB", 1, 1)
        self.n_f = _dsb(-25, -500, 500, " MHz")
        self.n_bw = _dsb(3, 0.1, 100, " MHz")
        self.g_nb = _Group("Nhiễu băng hẹp (Gauss)", [("SIR", self.n_sir), ("Tần số tâm", self.n_f), ("Băng thông", self.n_bw)])
        # xung
        self.i_inr = _dsb(10, -20, 60, " dB", 1, 1)
        self.i_rate = _dsb(3, 0.1, 100, " xung/ms")
        self.g_imp = _Group("Nhiễu xung (impulsive)", [("INR", self.i_inr), ("Mật độ", self.i_rate)],
                            "Các gai nhiễu ngắn ngẫu nhiên (đánh lửa, chuyển mạch).")
        # radar lạ
        self.s_sir = _dsb(8, -20, 60, " dB", 1, 1)
        self.s_mod = QComboBox()
        for k, (nm, _) in signals.MOD_INFO.items():
            self.s_mod.addItem(f"{nm} [{k}]", k)
        self.s_mod.setCurrentIndex(self.s_mod.findData("LFM_UP"))
        self.s_pw = _dsb(5, 0.5, 100, " µs")
        self.s_pri = _dsb(33, 2, 1000, " µs")
        self.s_f = _dsb(-30, -500, 500, " MHz")
        self.s_bw = _dsb(8, 0.5, 100, " MHz")
        self.g_spur = _Group("Xung radar lạ (bất đồng bộ)", [("SIR", self.s_sir), ("Dạng điều chế", self.s_mod),
                                                               ("PW", self.s_pw), ("PRI", self.s_pri),
                                                               ("Lệch tần", self.s_f), ("Băng thông", self.s_bw)],
                             "Chuỗi xung của radar khác, PRI khác, chồng lẫn theo thời gian/tần số.")
        # kênh
        self.e_g = _dsb(-8, -40, 0, " dB", 1, 1)
        self.e_d = _dsb(1.5, 0.01, 50, " µs")
        self.g_echo = _Group("Đa đường (echo)", [("Biên độ tương đối", self.e_g), ("Trễ", self.e_d)],
                             "Bản sao trễ của tín hiệu gây nhiễu xuyên chip (ISI) – khó nhất với mã pha.")
        self.fade = _dsb(2, 0.1, 20, " dB", 1, 0.5)
        self.g_fade = _Group("Fading biên độ từng xung", [("Độ lệch chuẩn", self.fade)])
        self.pn = _dsb(20, 0.1, 500, " mrad/mẫu", 1, 5)
        self.g_pn = _Group("Nhiễu pha (random walk)", [("σ bước pha", self.pn)])
        # máy thu
        self.iq_g = _dsb(1, -6, 6, " dB", 2, 0.25)
        self.iq_p = _dsb(5, -30, 30, " °", 1, 1)
        self.g_iq = _Group("Mất cân bằng I/Q", [("Lệch biên độ", self.iq_g), ("Lệch pha", self.iq_p)])
        self.dc = _dsb(3, 0, 50, " % FS", 1, 0.5)
        self.g_dc = _Group("Lệch DC", [("Mức", self.dc)])
        self.drive = _dsb(1.6, 1.0, 10, " ×", 2, 0.1)
        self.g_clip = _Group("Quá tải/bão hòa ADC", [("Hệ số tăng ích", self.drive)],
                             "Nhân tín hiệu trước ADC; > 1 gây cắt đỉnh (clipping). Chỉ có tác dụng khi sinh mới.")
        for g in (self.g_awgn, self.g_tone, self.g_nb, self.g_imp, self.g_spur, self.g_echo, self.g_fade, self.g_pn,
                  self.g_iq, self.g_dc, self.g_clip):
            lay.addWidget(g)
        self.g_clip.setVisible(True)

    def hide_adc_drive(self):
        self.g_clip.setVisible(False)

    def value(self) -> Impairments:
        return Impairments(
            snr_db=self.snr.value() if self.g_awgn.isChecked() else None,
            noise_color=self.color.currentData(), noise_bw=self.nbw.value() * 1e6,
            tone_sir_db=self.t_sir.value() if self.g_tone.isChecked() else None, tone_freq=self.t_f.value() * 1e6,
            nb_sir_db=self.n_sir.value() if self.g_nb.isChecked() else None,
            nb_freq=self.n_f.value() * 1e6, nb_bw=self.n_bw.value() * 1e6,
            impulse_inr_db=self.i_inr.value() if self.g_imp.isChecked() else None, impulse_rate=self.i_rate.value(),
            spur_sir_db=self.s_sir.value() if self.g_spur.isChecked() else None,
            spur_mod=self.s_mod.currentData(), spur_pw=self.s_pw.value() * 1e-6, spur_pri=self.s_pri.value() * 1e-6,
            spur_freq=self.s_f.value() * 1e6, spur_bw=self.s_bw.value() * 1e6,
            echo_gain_db=self.e_g.value() if self.g_echo.isChecked() else None, echo_delay=self.e_d.value() * 1e-6,
            fading_db=self.fade.value() if self.g_fade.isChecked() else 0.0,
            phase_noise=self.pn.value() * 1e-3 if self.g_pn.isChecked() else 0.0,
            iq_gain_db=self.iq_g.value() if self.g_iq.isChecked() else 0.0,
            iq_phase_deg=self.iq_p.value() if self.g_iq.isChecked() else 0.0,
            dc_offset=self.dc.value() / 100 if self.g_dc.isChecked() else 0.0,
            adc_drive=self.drive.value() if self.g_clip.isChecked() and self.g_clip.isVisible() else 1.0)
