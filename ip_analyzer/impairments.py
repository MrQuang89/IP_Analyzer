"""Trộn nhiễu, tạp nhiễu và méo kênh/máy thu vào dữ liệu sạch để tăng độ phức tạp khi phân tích.

Thứ tự áp dụng:
  1. Kênh truyền:   đa đường (echo) → fading biên độ từng xung → nhiễu pha
  2. Cộng thêm:     nhiễu nền (trắng / hồng / thông thấp) + nhiễu đơn tần + nhiễu băng hẹp
                    + nhiễu xung + xung radar lạ (bất đồng bộ)
  3. Máy thu:       mất cân bằng I/Q, lệch DC, (ADC: lượng tử + bão hòa ở nơi gọi)
Công suất mọi thành phần cộng thêm được đặt theo công suất tín hiệu trong xung (p_sig):
SNR (nhiễu nền), SIR (nhiễu đơn tần / băng hẹp / xung radar lạ), INR (nhiễu xung).
Trường để mặc định (None / 0) = không áp dụng thành phần đó (dữ liệu sạch).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, fields

import numpy as np


@dataclass
class Impairments:
    # --- nhiễu nền
    snr_db: float | None = None        # None = không có nhiễu nền
    noise_color: str = "white"         # white | pink | lowpass
    noise_bw: float = 10e6             # băng thông tổng (Hz) khi lowpass
    # --- nhiễu đơn tần (CW)
    tone_sir_db: float | None = None
    tone_freq: float = 5e6
    # --- nhiễu băng hẹp
    nb_sir_db: float | None = None
    nb_freq: float = -10e6
    nb_bw: float = 2e6
    # --- nhiễu xung
    impulse_inr_db: float | None = None
    impulse_rate: float = 2.0          # số xung nhiễu / ms
    # --- xung radar lạ
    spur_sir_db: float | None = None
    spur_mod: str = "LFM_UP"
    spur_pw: float = 5e-6
    spur_pri: float = 33e-6
    spur_freq: float = -8e6
    spur_bw: float = 10e6
    # --- kênh truyền
    echo_gain_db: float | None = None
    echo_delay: float = 1e-6
    fading_db: float = 0.0             # độ lệch chuẩn biên độ từng xung (dB)
    phase_noise: float = 0.0           # độ lệch chuẩn bước pha ngẫu nhiên (rad/mẫu)
    # --- máy thu
    iq_gain_db: float = 0.0
    iq_phase_deg: float = 0.0
    dc_offset: float = 0.0             # phần trăm full-scale (0..1)
    adc_drive: float = 1.0             # >1: quá tải/bão hòa ADC

    def is_clean(self) -> bool:
        return self == Impairments()

    def active(self) -> list[str]:
        out = []
        if self.snr_db is not None:
            out.append(f"nhiễu nền {self.noise_color} SNR {self.snr_db:g} dB")
        if self.tone_sir_db is not None:
            out.append(f"đơn tần SIR {self.tone_sir_db:g} dB")
        if self.nb_sir_db is not None:
            out.append(f"băng hẹp SIR {self.nb_sir_db:g} dB")
        if self.impulse_inr_db is not None:
            out.append(f"nhiễu xung INR {self.impulse_inr_db:g} dB")
        if self.spur_sir_db is not None:
            out.append(f"radar lạ {self.spur_mod} SIR {self.spur_sir_db:g} dB")
        if self.echo_gain_db is not None:
            out.append(f"đa đường {self.echo_gain_db:g} dB")
        if self.fading_db:
            out.append(f"fading σ={self.fading_db:g} dB")
        if self.phase_noise:
            out.append("nhiễu pha")
        if self.iq_gain_db or self.iq_phase_deg:
            out.append("mất cân bằng I/Q")
        if self.dc_offset:
            out.append("lệch DC")
        if self.adc_drive != 1.0:
            out.append(f"ADC drive ×{self.adc_drive:g}")
        return out

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None):
        d = d or {}
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


def _unit_noise(n, rng):
    return (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)


def _shaped(n, fs, rng, color, bw, center=0.0):
    w = _unit_noise(n, rng)
    if color == "white":
        return w
    W = np.fft.fft(w)
    f = np.fft.fftfreq(n, 1 / fs)
    if color == "pink":
        H = 1 / np.sqrt(np.maximum(np.abs(f), fs / n))
    else:
        H = (np.abs(f) <= bw / 2).astype(float)
    out = np.fft.ifft(W * H)
    out /= np.sqrt(np.mean(np.abs(out) ** 2)) + 1e-30
    return out


def _amp(p_sig, db):
    return np.sqrt(p_sig / 10 ** (db / 10))


def apply_impairments(x, fs, imp: Impairments, rng, p_sig=1.0, pulses=None, real_if=False, unit_fs=1.0):
    """Áp dụng các méo/nhiễu lên x (phức, băng gốc). pulses: [(start, stop)] chỉ số xung.
    unit_fs: giá trị full-scale tính theo đơn vị của x (để đặt lệch DC)."""
    from . import signals  # tránh import vòng

    n = len(x)
    t = np.arange(n) / fs
    x = np.asarray(x, complex).copy()
    # ---- kênh
    if imp.echo_gain_db is not None:
        d = int(round(imp.echo_delay * fs))
        if 0 < d < n:
            y = np.zeros_like(x)
            y[d:] = x[:n - d]
            x = x + 10 ** (imp.echo_gain_db / 20) * y * np.exp(1j * rng.uniform(0, 2 * np.pi))
    if imp.fading_db > 0 and pulses:
        for a, b in pulses:
            x[a:b] *= 10 ** (rng.normal(0, imp.fading_db) / 20)
    if imp.phase_noise > 0:
        x *= np.exp(1j * np.cumsum(rng.normal(0, imp.phase_noise, n)))
    # ---- cộng thêm
    add = np.zeros(n, complex)
    if imp.snr_db is not None:
        nz = _shaped(n, fs, rng, imp.noise_color, imp.noise_bw)
        add += nz * _amp(p_sig, imp.snr_db) * (np.sqrt(2) if real_if else 1.0)
    if imp.tone_sir_db is not None:
        add += _amp(p_sig, imp.tone_sir_db) * np.exp(1j * (2 * np.pi * imp.tone_freq * t + rng.uniform(0, 2 * np.pi)))
    if imp.nb_sir_db is not None:
        nb = _shaped(n, fs, rng, "lowpass", max(imp.nb_bw, 4 * fs / n)) * np.exp(2j * np.pi * imp.nb_freq * t)
        add += nb * _amp(p_sig, imp.nb_sir_db)
    if imp.impulse_inr_db is not None:
        p = min(1.0, imp.impulse_rate / (fs * 1e-3))
        m = np.convolve((rng.random(n) < p).astype(float), np.ones(3), "same") > 0
        add += m * _unit_noise(n, rng) * _amp(p_sig, -imp.impulse_inr_db)
    if imp.spur_sir_db is not None:
        pulse, _ = signals.make_pulse(imp.spur_mod, fs, imp.spur_pw, rng, bw=imp.spur_bw)
        pri_n = max(len(pulse) + 8, int(round(imp.spur_pri * fs)))
        st = int(rng.uniform(0, pri_n))
        a0 = _amp(p_sig, imp.spur_sir_db)
        while st < n:
            seg = pulse[: n - st]
            add[st:st + len(seg)] += a0 * seg * np.exp(1j * (2 * np.pi * imp.spur_freq * t[st:st + len(seg)]
                                                              + rng.uniform(0, 2 * np.pi)))
            st += pri_n
    x = x + add
    if real_if and not imp.is_clean():
        f = np.fft.fftfreq(n, 1 / fs)
        x = np.fft.ifft(np.fft.fft(x) * (np.abs(f) < 0.24 * fs))
    # ---- máy thu
    if imp.iq_gain_db or imp.iq_phase_deg:
        g = 10 ** (imp.iq_gain_db / 20)
        ph = np.deg2rad(imp.iq_phase_deg)
        xr, xi = x.real, x.imag
        x = xr + 1j * g * (xi * np.cos(ph) + xr * np.sin(ph))
    if imp.dc_offset:
        x = x + imp.dc_offset * unit_fs * (1 + 1j) / np.sqrt(2)
    return x


def degrade_record(x, fs, imp: Impairments, seed=0):
    """Trộn nhiễu vào bản ghi sạch đã có (x phức, đơn vị full-scale = 1). Trả x phức mới."""
    from . import dsp

    rng = np.random.default_rng(seed)
    pulses, noise = dsp.detect_pulses(x, fs)
    p_sig = float(np.mean([p.amplitude ** 2 for p in pulses])) if pulses else float(np.mean(np.abs(x) ** 2))
    idx = [(p.start, p.stop) for p in pulses]
    return apply_impairments(x, fs, imp, rng, p_sig=p_sig, pulses=idx, unit_fs=1.0)


def quantize_iq(x, bits=12):
    """x phức (full-scale = 1) → mảng int16 (N,2) có bão hòa."""
    full = 2 ** (bits - 1)
    return np.stack([np.clip(np.round(x.real * full), -full, full - 1),
                     np.clip(np.round(x.imag * full), -full, full - 1)], axis=1).astype(np.int16)
