"""Bộ sinh dữ liệu giả lập: chuỗi xung radar có điều chế nội xung (MOP), đã số hóa (ADC).

Mô hình: mỗi xung là đường bao phức đơn vị s(t) = exp(j*phi(t)) (băng gốc), được
dịch tần f_off, đặt tại các thời điểm TOA, cộng nhiễu Gauss phức (AWGN) theo SNR
cho trước rồi lượng tử hóa ADC (mặc định 12 bit, lưu int16).
Hai định dạng đầu ra: IQ (I/Q xen kẽ) hoặc thực trung tần (real IF).
"""
from __future__ import annotations

import numpy as np

# ----------------------------------------------------------------------------
# Danh mục các dạng điều chế
# ----------------------------------------------------------------------------
# key -> (tên hiển thị, họ phân loại dùng để chấm điểm)
MOD_INFO = {
    "CW":            ("Xung đơn tần (không điều chế)", "CW"),
    "LFM_UP":        ("LFM tăng tần", "LFM"),
    "LFM_DOWN":      ("LFM giảm tần", "LFM"),
    "NLFM":          ("NLFM (luật tan)", "NLFM"),
    "SFM":           ("SFM (điều tần hình sin)", "SFM"),
    "BPSK_BARKER13": ("BPSK mã Barker-13", "BPSK"),
    "BPSK_MSEQ31":   ("BPSK chuỗi m-31", "BPSK"),
    "QPSK":          ("QPSK (mã 4 pha ngẫu nhiên)", "QPSK"),
    "FRANK":         ("Mã đa pha Frank", "FRANK_P1"),
    "P1":            ("Mã đa pha P1", "FRANK_P1"),
    "P3":            ("Mã đa pha P3", "P3_P4"),
    "P4":            ("Mã đa pha P4", "P3_P4"),
    "BFSK":          ("FSK 2 mức", "FSK"),
    "COSTAS":        ("FSK Costas 6 tông", "FSK"),
    "MFSK4":         ("FSK 4 mức", "FSK"),
}
MOD_KEYS = list(MOD_INFO)

BARKER = {
    2: [1, -1], 3: [1, 1, -1], 4: [1, 1, -1, 1], 5: [1, 1, 1, -1, 1],
    7: [1, 1, 1, -1, -1, 1, -1], 11: [1, 1, 1, -1, -1, -1, 1, -1, -1, 1, -1],
    13: [1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1],
}
_MSEQ_TAPS = {3: (3, 2), 4: (4, 3), 5: (5, 3), 6: (6, 5), 7: (7, 6)}
WELCH_COSTAS6 = [1, 3, 2, 6, 4, 5]  # Costas array bậc 6 (Welch, p=7, g=3)


def mseq(n: int = 5) -> np.ndarray:
    """Chuỗi m (LFSR) độ dài 2^n - 1, giá trị ±1."""
    a, b = _MSEQ_TAPS[n]
    state = [1] * n
    out = []
    for _ in range(2 ** n - 1):
        out.append(state[-1])
        fb = state[a - 1] ^ state[b - 1]
        state = [fb] + state[:-1]
    return 1 - 2 * np.array(out, dtype=float)


# ----------------------------------------------------------------------------
# Sinh từng xung
# ----------------------------------------------------------------------------
def _ramp(n: int, r: int = 4) -> np.ndarray:
    """Đường bao chữ nhật có sườn lên/xuống ngắn (r mẫu)."""
    w = np.ones(n)
    k = np.sin(0.5 * np.pi * (np.arange(r) + 0.5) / r) ** 2
    w[:r] = k
    w[-r:] = k[::-1]
    return w


def _chips(phases, fs, pw, min_spc=8):
    n = len(phases)
    spc = max(min_spc, int(round(pw * fs / n)))
    return np.repeat(np.exp(1j * np.asarray(phases)), spc), spc


def _fsk(freqs, fs, pw):
    n = len(freqs)
    spc = max(8, int(round(pw * fs / n)))
    f = np.repeat(np.asarray(freqs, float), spc)
    return np.exp(1j * 2 * np.pi * np.cumsum(f) / fs), spc


def make_pulse(mod: str, fs: float, pw: float, rng: np.random.Generator,
               bw: float = 10e6, n_chips: int | None = None, **kw):
    """Trả về (xung phức đơn vị, truth dict). pw thực tế có thể được làm tròn theo chip."""
    truth = {"mod": mod, "family": MOD_INFO[mod][1]}
    n = max(16, int(round(pw * fs)))
    t = np.arange(n) / fs
    if mod == "CW":
        s = np.ones(n, complex)
    elif mod in ("LFM_UP", "LFM_DOWN"):
        k = (1 if mod == "LFM_UP" else -1) * bw / (n / fs)
        s = np.exp(1j * np.pi * k * (t - t[-1] / 2) ** 2)
        truth.update(bw=bw, chirp_rate=k)
    elif mod == "NLFM":
        a = kw.get("tan_a", 1.3)
        u = 2 * np.arange(n) / (n - 1) - 1
        f = 0.5 * bw * np.tan(a * u) / np.tan(a)
        s = np.exp(1j * 2 * np.pi * np.cumsum(f) / fs)
        truth.update(bw=bw)
    elif mod == "SFM":
        cycles = kw.get("cycles", 2.5)
        fm = cycles / (n / fs)
        dev = bw / 2
        s = np.exp(1j * (dev / fm) * np.sin(2 * np.pi * fm * t))
        truth.update(bw=bw, fm=fm, dev=dev, beta=dev / fm)
    elif mod == "BPSK_BARKER13":
        code = np.array(BARKER[13], float)
        s, spc = _chips(np.where(code > 0, 0, np.pi), fs, pw)
        truth.update(code=code.astype(int).tolist(), n_chips=13, chip=spc / fs)
    elif mod == "BPSK_MSEQ31":
        code = mseq(5)
        s, spc = _chips(np.where(code > 0, 0, np.pi), fs, pw)
        truth.update(code=code.astype(int).tolist(), n_chips=31, chip=spc / fs)
    elif mod == "QPSK":
        nc = n_chips or 32
        ph = rng.integers(0, 4, nc) * np.pi / 2
        s, spc = _chips(ph, fs, pw)
        truth.update(n_chips=nc, chip=spc / fs, phase_idx=(ph / (np.pi / 2)).astype(int).tolist())
    elif mod in ("FRANK", "P1"):
        N = kw.get("N", 6)
        i = np.arange(N)[:, None]   # mẫu trong nhóm (0..N-1)
        j = np.arange(N)[None, :]   # chỉ số nhóm tần số
        if mod == "FRANK":
            ph = 2 * np.pi / N * i * j
        else:
            ph = -np.pi / N * (N - (2 * (j + 1) - 1)) * (j * N + i)
        ph = ph.T.reshape(-1)       # nhóm j chạy chậm, mẫu i chạy nhanh
        s, spc = _chips(ph, fs, pw)
        truth.update(N=N, n_chips=N * N, chip=spc / fs)
    elif mod in ("P3", "P4"):
        nc = n_chips or 64
        k = np.arange(nc)
        ph = np.pi * k ** 2 / nc - (np.pi * k if mod == "P4" else 0)
        s, spc = _chips(ph, fs, pw)
        truth.update(n_chips=nc, chip=spc / fs)
    elif mod == "BFSK":
        hops = kw.get("hops", 8)
        bits = rng.integers(0, 2, hops)
        bits[0], bits[1] = 0, 1
        sep = kw.get("sep", bw)
        s, spc = _fsk((bits - 0.5) * sep, fs, pw)
        truth.update(levels=[-sep / 2, sep / 2], hops=hops, hop_seq=bits.tolist(), chip=spc / fs, bw=sep)
    elif mod == "COSTAS":
        c = np.array(WELCH_COSTAS6)
        df = bw / (len(c) - 1)
        s, spc = _fsk((c - (len(c) + 1) / 2) * df, fs, pw)
        truth.update(levels=((np.arange(1, 7) - 3.5) * df).tolist(), hops=6, hop_seq=c.tolist(),
                     chip=spc / fs, bw=bw, spacing=df)
    elif mod == "MFSK4":
        hops = kw.get("hops", 8)
        sym = rng.integers(0, 4, hops)
        sym[:4] = [0, 3, 1, 2]
        df = bw / 3
        s, spc = _fsk((sym - 1.5) * df, fs, pw)
        truth.update(levels=((np.arange(4) - 1.5) * df).tolist(), hops=hops, hop_seq=sym.tolist(),
                     chip=spc / fs, bw=bw, spacing=df)
    else:
        raise ValueError(f"Không hỗ trợ điều chế: {mod}")
    s = s * _ramp(len(s))
    truth["pw"] = len(s) / fs
    return s, truth


# ----------------------------------------------------------------------------
# Sinh chuỗi xung đã số hóa
# ----------------------------------------------------------------------------
def make_record(mod: str, fs: float = 100e6, pw: float = 10e-6, pri: float = 40e-6,
                n_pulses: int = 6, snr_db: float | None = 15.0, f_off: float = 0.0,
                bw: float = 10e6, adc_bits: int = 12, fmt: str = "iq",
                if_freq: float | None = None, jitter: float = 0.0, seed: int = 0,
                imp=None, **kw):
    """Sinh bản ghi số hóa. Trả (samples int16, meta dict).

    samples: (N,2) nếu fmt='iq'; (N,) nếu fmt='real'.
    Nhiễu/tạp nhiễu: truyền `imp` (ip_analyzer.impairments.Impairments) hoặc chỉ `snr_db`
    (nhiễu nền trắng; snr_db=None → dữ liệu sạch). SNR tính trên mỗi mẫu, trong toàn băng fs.
    """
    from .impairments import Impairments, apply_impairments

    rng = np.random.default_rng(seed)
    pulse, truth = make_pulse(mod, fs, pw, rng, bw=bw, **kw)
    npw = len(pulse)
    lead = int(0.25 * pri * fs)
    pri_n = int(round(pri * fs))
    total = lead + pri_n * n_pulses
    toas, idx = [], []
    x = np.zeros(total, complex)
    for k in range(n_pulses):
        j = int(round(rng.uniform(-jitter, jitter) * pri * fs)) if jitter else 0
        st = lead + k * pri_n + j
        toas.append(st / fs)
        idx.append((st, st + npw))
        x[st:st + npw] += pulse * np.exp(1j * rng.uniform(0, 2 * np.pi))
    n = np.arange(total)
    x *= np.exp(2j * np.pi * f_off * n / fs)
    imp = imp if imp is not None else Impairments(snr_db=snr_db)
    real = fmt != "iq"
    x = apply_impairments(x, fs, imp, rng, p_sig=1.0, pulses=idx, real_if=real, unit_fs=2.0)
    snr_db = imp.snr_db
    full = 2 ** (adc_bits - 1) - 1
    if fmt == "iq":
        y = x * 0.5 * imp.adc_drive * full
        samples = np.stack([np.clip(np.round(y.real), -full - 1, full),
                            np.clip(np.round(y.imag), -full - 1, full)], axis=1).astype(np.int16)
        file_fmt = "iq_int16"
    else:
        if_freq = if_freq if if_freq is not None else fs / 4
        r = (x * np.exp(2j * np.pi * if_freq * n / fs)).real
        samples = np.clip(np.round(r * 0.35 * imp.adc_drive * full), -full - 1, full).astype(np.int16)
        file_fmt = "real_int16"
    truth.update(f_off=f_off, snr_db=snr_db)
    meta = {
        "version": 1, "format": file_fmt, "fs": fs, "adc_bits": adc_bits,
        "if_freq": if_freq if fmt != "iq" else 0.0, "n_samples": int(total),
        "pri": pri, "n_pulses": n_pulses, "toas": toas, "snr_db": snr_db,
        "impairments": imp.to_dict(), "clean": imp.is_clean(),
        "truth": truth,
    }
    return samples, meta
