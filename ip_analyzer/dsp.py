"""Các khối xử lý tín hiệu cơ bản: phát hiện xung, lọc theo băng chiếm dụng,
tần số tức thời, phổ, STFT, tự tương quan (nén xung)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d, binary_closing, binary_dilation, label
from scipy.signal import stft as _stft
from scipy.signal.windows import tukey


# ----------------------------------------------------------------------------
# Phát hiện xung
# ----------------------------------------------------------------------------
@dataclass
class PulseInfo:
    start: int          # chỉ số mẫu sườn lên (mức -3 dB)
    stop: int           # chỉ số mẫu sườn xuống (không gồm)
    toa: float          # s
    pw: float           # s
    amplitude: float    # biên độ hiệu dụng (đã trừ nhiễu)
    snr_db: float       # SNR trên mỗi mẫu (toàn băng fs)


def detect_pulses(x: np.ndarray, fs: float, min_len: int = 16, thr_frac: float = 0.12):
    """Phát hiện xung theo đường bao công suất. Trả (list[PulseInfo], noise_power)."""
    p = np.abs(x) ** 2
    L = 8
    ps = uniform_filter1d(p, L, mode="nearest")
    noise = max(float(np.median(ps)) * 1.05, 1e-12)   # dữ liệu sạch: nền ≈ 0
    top = float(np.percentile(ps, 99))
    if top < 4 * noise:
        return [], noise
    sig_ps = max(float(np.median(ps)) - float(np.percentile(ps, 16)), 0.0)   # độ lệch chuẩn của nền sau làm trơn
    thr = max(noise + thr_frac * (top - noise), noise + 4.0 * sig_ps)
    mask = ps > thr
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    starts, stops = np.where(d == 1)[0], np.where(d == -1)[0]
    # gộp các khoảng hở ngắn
    runs: list[list[int]] = []
    for a, b in zip(starts, stops):
        if runs and a - runs[-1][1] < 2 * L:
            runs[-1][1] = b
        else:
            runs.append([a, b])
    ps4 = uniform_filter1d(p, 4, mode="nearest")
    out = []
    for a, b in runs:
        if b - a < min_len:
            continue
        core = ps[a + (b - a) // 4: b - (b - a) // 4]
        plateau = float(np.median(core))
        if len(core) > 8 and np.std(core) / max(np.mean(core), 1e-18) > 0.6:
            continue   # đỉnh nhiễu ngẫu nhiên (đường bao không phẳng) – không phải xung
        half = noise + 0.5 * (plateau - noise)
        lo, hi = max(0, a - 2 * L), min(len(p), b + 2 * L)
        above = np.where(ps4[lo:hi] > half)[0]
        if len(above) < min_len:
            continue
        s0, s1 = lo + above[0], lo + above[-1] + 1
        snr = max(plateau - noise, 1e-12) / noise
        out.append(PulseInfo(int(s0), int(s1), s0 / fs, (s1 - s0) / fs,
                             float(np.sqrt(max(plateau - noise, 0.0))), 10 * np.log10(snr)))
    return out, noise


class NoiseModel:
    """Phổ công suất nhiễu đo từ các đoạn không có xung (nền nhiễu có thể không trắng, vd. IF thực)."""

    def __init__(self, x, fs, pulses):
        self.x, self.fs = x, fs
        mask = np.ones(len(x), bool)
        for p in pulses:
            mask[max(0, p.start - 64):p.stop + 64] = False
        edges = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
        self.gaps = [(a, b) for a, b in zip(np.where(edges == 1)[0], np.where(edges == -1)[0])]
        self._cache = {}

    def psd(self, n, nfft):
        key = (n, nfft)
        if key in self._cache:
            return self._cache[key]
        acc, cnt = np.zeros(nfft), 0
        w = tukey(n, 0.25)
        for a, b in self.gaps:
            for s0 in range(a, b - n + 1, max(n, 1)):
                X = np.fft.fftshift(np.fft.fft(self.x[s0:s0 + n] * w, nfft))
                acc += np.abs(X) ** 2 / np.sum(w ** 2)
                cnt += 1
                if cnt >= 8:
                    break
            if cnt >= 8:
                break
        out = acc / cnt if cnt else None
        self._cache[key] = out
        return out


# ----------------------------------------------------------------------------
# Phổ & băng chiếm dụng
# ----------------------------------------------------------------------------
def spectrum(x: np.ndarray, fs: float, nfft: int | None = None, window: bool | str = True):
    n = len(x)
    nfft = nfft or int(2 ** np.ceil(np.log2(max(n, 8) * 2)))
    if window == "tukey":
        w = tukey(n, 0.25)
    else:
        w = np.hanning(n) if window else np.ones(n)
    X = np.fft.fftshift(np.fft.fft(x * w, nfft))
    f = np.fft.fftshift(np.fft.fftfreq(nfft, 1 / fs))
    psd = np.abs(X) ** 2 / np.sum(w ** 2)
    return f, psd


def occupied_band(x: np.ndarray, fs: float, noise_model: NoiseModel | None = None):
    """Tìm dải tần chiếm dụng của một xung (bao lồi phổ vượt ngưỡng nhiễu).

    Trả dict: f_lo, f_hi, center, bw, snr_band_db, noise_psd.
    """
    n = len(x)
    f, psd = spectrum(x, fs, window="tukey")
    nfft = len(psd)
    k = max(8, 4 * nfft // max(n, 1))
    sm = uniform_filter1d(psd, k, mode="nearest")
    # P30 của phân bố mũ (chu kỳ đồ) = 0.357 * trung bình -> ước lượng công suất nhiễu/bin
    ref = noise_model.psd(n, nfft) if noise_model is not None else None
    if ref is not None:
        nref = uniform_filter1d(ref, k, mode="nearest")
        noise = float(np.mean(ref))
    else:   # dự phòng: P30 của phân bố mũ = 0.357 * trung bình
        noise = float(np.percentile(psd, 30)) / 0.357
        nref = np.full_like(sm, noise)
    # ngưỡng: > 5x nhiễu cục bộ và > -35 dB so với đỉnh phổ (loại thùy phụ/rò phổ)
    # vạch phổ nhiễu dừng (đơn tần...) có sẵn trong nền nhiễu: loại khỏi bao lồi và sẽ được lọc notch
    lines = np.zeros(nfft, bool)
    line_core = np.zeros(nfft, bool)
    if ref is not None:
        base = median_filter(nref, size=max(31, nfft // 16), mode="nearest")
        line_core = nref > 15.0 * base
        lines = binary_dilation(line_core, structure=np.ones(k + 5, bool))
    above = (sm > np.maximum(5.0 * nref, 3e-4 * sm.max())) & ~lines
    if not above.any():
        c = f[int(np.argmax(sm))]
        return dict(f_lo=c, f_hi=c, center=c, bw=0.0, snr_band_db=0.0, noise_psd=noise, notches=[])
    gap = max(3, int(0.08 * nfft))
    closed = binary_closing(np.pad(above, gap), structure=np.ones(gap, bool))[gap:-gap]
    lab, nl = label(closed)
    mass = {i: psd[lab == i].sum() for i in range(1, nl + 1)}
    mmax = max(mass.values())
    keep = [i for i, m in mass.items() if m >= 0.02 * mmax]   # gồm cả các tông FSK tách rời
    idx = np.where(np.isin(lab, keep))[0]
    lo, hi = idx[0], idx[-1]
    # chỉ giữ phần thực sự vượt ngưỡng trong vùng
    sel = np.where(above[lo:hi + 1])[0]
    lo, hi = lo + sel[0], lo + sel[-1]
    df = fs / nfft
    margin = int(2 * nfft / max(n, 1)) + 1
    lo, hi = max(0, lo - margin), min(nfft - 1, hi + margin)
    nb = hi - lo + 1
    nb_noise = nref[lo:hi + 1].sum()
    sig = max(psd[lo:hi + 1].sum() - nb_noise, 1e-18)
    snr_band = sig / max(nb_noise, 1e-18)
    ps = psd[lo:hi + 1]
    center = float(np.sum(f[lo:hi + 1] * ps) / ps.sum())
    notch = []
    if line_core.any():   # chỉ khoét các vạch THỰC SỰ hẹp và rất mạnh (đơn tần), không khoét nhiễu băng rộng
        d = np.diff(np.concatenate([[0], line_core.astype(int), [0]]))
        for a_, b_ in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            if b_ - a_ <= 40 and nref[a_:b_].max() > 50.0 * base[a_:b_].min() and b_ > lo and a_ < hi:
                notch.append((float(f[max(a_ - 2, 0)]), float(f[min(b_ + 2, nfft - 1)])))
    return dict(f_lo=float(f[lo]), f_hi=float(f[hi]), center=center, notches=notch,
                bw=float((hi - lo) * df), snr_band_db=float(10 * np.log10(snr_band)),
                noise_psd=noise)


def band_filter(x: np.ndarray, fs: float, f_lo: float, f_hi: float, notches=None):
    """Lọc thông dải miền tần số với sườn mềm (tăng SNR trước khi đo tần số/pha)."""
    n = len(x)
    f = np.fft.fftfreq(n, 1 / fs)
    tw = max(0.1 * (f_hi - f_lo), 4 * fs / n)
    h = np.clip((f - (f_lo - tw)) / tw, 0, 1) * np.clip(((f_hi + tw) - f) / tw, 0, 1)
    for a, b in (notches or []):          # khoét vạch nhiễu đơn tần nằm trong băng
        h = h * (1 - ((f >= a) & (f <= b)))
    return np.fft.ifft(np.fft.fft(x) * h)


def occupied_bw99(x: np.ndarray, fs: float):
    f, psd = spectrum(x, fs)
    c = np.cumsum(psd)
    c /= c[-1]
    return float(f[np.searchsorted(c, 0.995)] - f[np.searchsorted(c, 0.005)])


# ----------------------------------------------------------------------------
# Tần số tức thời / STFT / tự tương quan
# ----------------------------------------------------------------------------
def inst_freq(x: np.ndarray, fs: float, med: int = 9, avg: int = 9):
    """Tần số tức thời (Hz) theo pha sai phân bậc 1 + lọc trung vị + trung bình.
    Độ dài N-1 (mẫu n ứng với khoảng [n, n+1])."""
    d = np.angle(x[1:] * np.conj(x[:-1]))
    if med > 1:
        d = median_filter(d, med, mode="nearest")
    if avg > 1:
        d = uniform_filter1d(d, avg, mode="nearest")
    return d * fs / (2 * np.pi)


def spectrogram(x: np.ndarray, fs: float, nperseg: int = 64):
    nperseg = int(min(nperseg, max(8, len(x) // 4)))
    f, t, Z = _stft(x, fs=fs, nperseg=nperseg, noverlap=nperseg - max(1, nperseg // 8),
                    return_onesided=False, boundary=None, padded=False)
    order = np.argsort(f)
    return f[order], t, np.abs(Z[order]) ** 2


def autocorr_mag(x: np.ndarray):
    """|R(τ)| chuẩn hóa (đầu ra bộ lọc phối hợp với chính xung) — dùng cho nén xung."""
    n = len(x)
    nf = int(2 ** np.ceil(np.log2(2 * n)))
    X = np.fft.fft(x, nf)
    r = np.fft.ifft(np.abs(X) ** 2)
    r = np.concatenate([r[-(n - 1):], r[:n]])
    m = np.abs(r)
    return np.arange(-(n - 1), n), m / m.max()
