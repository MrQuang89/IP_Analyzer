"""Các hàm vẽ cho giao diện (matplotlib)."""
from __future__ import annotations

import numpy as np

from .. import dsp
from ..analyzer import RecordResult
from ..classify import PulseResult

C_SIG, C_ACC, C_WARN = "#1f77b4", "#d62728", "#ff7f0e"


def _us(t):
    return np.asarray(t) * 1e6


def plot_train(fig, x, fs, rr: RecordResult):
    fig.clear()
    ax1 = fig.add_subplot(211)
    t = np.arange(len(x)) / fs
    step = max(1, len(x) // 20000)
    ax1.plot(_us(t[::step]), x.real[::step], lw=0.5, color=C_SIG, label="I")
    ax1.plot(_us(t[::step]), x.imag[::step], lw=0.5, color=C_WARN, alpha=0.7, label="Q")
    for i, p in enumerate(rr.pulses):
        ax1.axvspan(p.info.toa * 1e6, (p.info.toa + p.info.pw) * 1e6, color="green", alpha=0.12)
        ax1.text(p.info.toa * 1e6, ax1.get_ylim()[1] * 0.9, f"#{i + 1}", fontsize=8, color="green")
    ax1.set_xlabel("Thời gian (µs)")
    ax1.set_ylabel("Biên độ (FS)")
    ax1.set_title("Chuỗi xung số hóa (I/Q) và các xung phát hiện được")
    ax1.legend(loc="upper right", fontsize=8)
    ax1.grid(alpha=0.3)
    ax2 = fig.add_subplot(212)
    env = 20 * np.log10(np.abs(x) + 1e-6)
    ax2.plot(_us(t[::step]), env[::step], lw=0.6, color="k")
    ax2.axhline(10 * np.log10(rr.noise_power), color=C_ACC, ls="--", lw=0.8, label="nền nhiễu")
    ax2.set_xlabel("Thời gian (µs)")
    ax2.set_ylabel("|x| (dBFS)")
    ax2.set_title("Đường bao")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    fig.tight_layout()


def plot_pulse(fig, x, fs, pr: PulseResult):
    fig.clear()
    y = pr.y
    n = len(y)
    t = _us(np.arange(n) / fs)
    ax = fig.add_subplot(221)
    ax.plot(t, np.abs(y), color="k", lw=0.8)
    ax.set_title("Đường bao biên độ (sau lọc băng)")
    ax.set_xlabel("t (µs)")
    ax.grid(alpha=0.3)
    ax = fig.add_subplot(222)
    fi = pr.f_inst
    ax.plot(t[:len(fi)], fi / 1e6, color=C_SIG, lw=0.9)
    if pr.levels is not None:
        for lv in pr.levels:
            ax.axhline(lv / 1e6, color=C_ACC, ls=":", lw=0.8)
    if pr.chip_edges is not None:
        for e in pr.chip_edges:
            ax.axvline(e / fs * 1e6, color="gray", lw=0.3)
    ax.set_title("Tần số tức thời f(t)")
    ax.set_xlabel("t (µs)")
    ax.set_ylabel("MHz")
    ax.grid(alpha=0.3)
    ax = fig.add_subplot(223)
    ax.plot(t, pr.phase, color=C_WARN, lw=0.8)
    if pr.chip_edges is not None:
        for e in pr.chip_edges:
            ax.axvline(e / fs * 1e6, color="gray", lw=0.3)
    ax.set_title("Pha tức thời (đã bỏ sóng mang TB)")
    ax.set_xlabel("t (µs)")
    ax.set_ylabel("rad")
    ax.grid(alpha=0.3)
    ax = fig.add_subplot(224)
    f, tt, S = dsp.spectrogram(y, fs, 64)
    ax.pcolormesh(_us(tt), f / 1e6, 10 * np.log10(S + 1e-12), shading="auto", cmap="viridis",
                  vmin=10 * np.log10(S.max()) - 45)
    lo, hi = pr.band.get("f_lo", f[0]), pr.band.get("f_hi", f[-1])
    ax.set_ylim(lo / 1e6 - 3, hi / 1e6 + 3)
    ax.set_title("Phổ-thời gian (STFT)")
    ax.set_xlabel("t (µs)")
    ax.set_ylabel("MHz")
    fig.tight_layout()


def plot_spectrum(fig, x, fs, pr: PulseResult):
    fig.clear()
    seg = x[pr.info.start:pr.info.stop]
    f, p = dsp.spectrum(seg, fs, window="tukey")
    ax = fig.add_subplot(211)
    ax.plot(f / 1e6, 10 * np.log10(p + 1e-15), lw=0.7, color=C_SIG)
    ax.axvspan(pr.band["f_lo"] / 1e6, pr.band["f_hi"] / 1e6, color="green", alpha=0.12,
               label=f"dải chiếm dụng {(pr.band['bw']) / 1e6:.2f} MHz")
    ax.axvline(pr.band["center"] / 1e6, color=C_ACC, ls="--", lw=0.8, label="tâm phổ")
    ax.set_title("Phổ công suất của xung")
    ax.set_xlabel("MHz")
    ax.set_ylabel("dB")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = fig.add_subplot(212)
    lag, m = dsp.autocorr_mag(pr.y)
    ax.plot(lag / fs * 1e6, 20 * np.log10(m + 1e-6), lw=0.8, color="k")
    ax.set_ylim(-60, 3)
    w = np.where(m > 0.707)[0]
    res = (w[-1] - w[0] + 1) / fs if len(w) else 0
    ax.set_title(f"Tự tương quan / nén xung (độ rộng -3 dB ≈ {res * 1e9:.0f} ns, "
                 f"hệ số nén ≈ {pr.info.pw / res if res else 0:.1f})")
    ax.set_xlabel("trễ (µs)")
    ax.set_ylabel("dB")
    ax.grid(alpha=0.3)
    fig.tight_layout()
