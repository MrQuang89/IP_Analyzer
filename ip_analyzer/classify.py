"""Phân tích & phân loại điều chế nội xung cho một xung đã tách.

Quy trình (chi tiết ở docs/Thiet_ke_phan_mem.md):
  1. Ước lượng dải chiếm dụng B_h bằng phổ xung, lọc thông dải (tăng SNR).
  2. Tần số tức thời f(t) bằng pha sai phân + trung vị. Nếu độ rộng phân vị
     R = P95-P5 của f(t) so với B_h lớn  -> nhánh ĐIỀU TẦN (FM): FSK / LFM / NLFM / SFM.
     Ngược lại -> nhánh TẦN SỐ KHÔNG ĐỔI: CW hoặc ĐIỀU PHA (BPSK/QPSK/đa pha).
  3. Nhánh điều pha: dò điểm nhảy pha -> chu kỳ chip -> pha từng chip -> sai phân pha
     -> mạng pha (M mức) / cấu trúc bậc hai (Frank/P1, P3/P4) -> giải mã.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import find_peaks
from scipy.ndimage import uniform_filter1d

from . import dsp
from .signals import BARKER, mseq


@dataclass
class PulseResult:
    info: dsp.PulseInfo
    family: str                    # CW, LFM, NLFM, SFM, FSK, BPSK, QPSK, FRANK_P1, P3_P4, UNKNOWN
    name: str                      # tên chi tiết, vd "BPSK – Barker-13"
    params: dict = field(default_factory=dict)   # tham số nội xung (đơn vị SI)
    confidence: float = 0.0
    notes: list = field(default_factory=list)
    # dữ liệu phục vụ vẽ
    y: np.ndarray | None = None        # xung đã lọc
    f_inst: np.ndarray | None = None   # tần số tức thời (Hz), độ dài len(y)-1
    phase: np.ndarray | None = None    # pha unwrap (rad) sau khi bỏ sóng mang trung bình
    band: dict = field(default_factory=dict)
    chip_edges: np.ndarray | None = None
    levels: np.ndarray | None = None


FAMILY_NAMES = {
    "CW": "Xung đơn tần (không điều chế nội xung)",
    "LFM": "LFM – điều tần tuyến tính",
    "NLFM": "NLFM – điều tần phi tuyến",
    "SFM": "SFM – điều tần hình sin",
    "FSK": "FSK – khóa dịch tần / nhảy tần",
    "BPSK": "BPSK – điều pha nhị phân",
    "QPSK": "Điều pha 4 mức (QPSK)",
    "FRANK_P1": "Mã đa pha kiểu Frank/P1 (tần số bậc thang)",
    "P3_P4": "Mã đa pha kiểu P3/P4 (tần số tuyến tính rời rạc)",
    "UNKNOWN": "Không xác định",
}


# ----------------------------------------------------------------------------
# Tiện ích
# ----------------------------------------------------------------------------
def _wrap(a):
    return np.angle(np.exp(1j * np.asarray(a)))


def _clip01(v):
    return float(np.clip(v, 0.0, 1.0))


# ----------------------------------------------------------------------------
# Nhánh điều tần
# ----------------------------------------------------------------------------
def _fsk_levels(f: np.ndarray):
    lo, hi = np.percentile(f, [1, 99])
    span = hi - lo
    if span <= 0:
        return None
    nb = 48
    h, edges = np.histogram(f, bins=nb, range=(lo - 0.04 * span, hi + 0.04 * span))
    centers = 0.5 * (edges[1:] + edges[:-1])
    nonempty = h >= 0.04 * h.max()
    # cụm = các bin không rỗng liên tiếp, cho phép hở 1 bin
    clusters, cur = [], []
    gap = 0
    for i in range(nb):
        if nonempty[i]:
            cur.append(i)
            gap = 0
        elif cur:
            gap += 1
            if gap >= 2:
                clusters.append(cur)
                cur, gap = [], 0
    if cur:
        clusters.append(cur)
    lv, mass = [], []
    for c in clusters:
        m = h[c[0]:c[-1] + 1].sum()
        if m >= 0.03 * len(f):
            lv.append(np.sum(centers[c[0]:c[-1] + 1] * h[c[0]:c[-1] + 1]) / m)
            mass.append(m)
    if len(lv) < 2:
        return None
    if sum(mass) < 0.85 * len(f):
        return None
    return np.array(lv)


def _is_costas(seq):
    seq = np.asarray(seq)
    n = len(seq)
    if sorted(seq.tolist()) != list(range(n)):
        return False
    for d in range(1, n):
        diffs = seq[d:] - seq[:-d]
        if len(set(diffs.tolist())) != len(diffs):
            return False
    return True


def _analyze_fsk(f, levels, fs, pw):
    levels = np.sort(levels)
    idx = np.argmin(np.abs(f[:, None] - levels[None, :]), axis=1)
    # run-length
    change = np.where(np.diff(idx) != 0)[0] + 1
    bounds = np.concatenate([[0], change, [len(idx)]])
    runs = [(bounds[i], bounds[i + 1], idx[bounds[i]]) for i in range(len(bounds) - 1)]
    # bỏ các run quá ngắn (nhiễu chuyển tiếp)
    min_run = max(6, int(0.01 * len(f)))
    good = [r for r in runs if r[1] - r[0] >= min_run]
    # gộp các run kề nhau cùng mức
    merged = []
    for a, b, k in good:
        if merged and merged[-1][2] == k:
            merged[-1] = (merged[-1][0], b, k)
        else:
            merged.append((a, b, k))
    lens = np.array([b - a for a, b, _ in merged])
    # độ rộng bước: run nhỏ nhất ở phần trong (bỏ run đầu/cuối bị cắt)
    inner = lens[1:-1] if len(lens) > 2 else lens
    hop = float(np.min(inner)) if len(inner) else float(len(f) / max(len(levels), 1))
    # tinh chỉnh: ước lượng hop sao cho các run là bội số nguyên
    n_hops = max(len(levels) if len(merged) == len(levels) else 1, int(round(len(f) / hop)))
    seq = [int(idx[min(len(f) - 1, int((i + 0.5) * len(f) / n_hops))]) for i in range(n_hops)]
    return seq, pw / n_hops


def _analyze_fm(y, f_inst, fs, ob, tr, R, pw):
    f = f_inst[tr:-tr]
    t = np.arange(len(f)) / fs
    span = float(np.subtract(*np.percentile(f, [98, 2])))
    res = {"family": "UNKNOWN", "name": "", "params": {}, "conf": 0.0, "notes": []}
    lv = _fsk_levels(f)
    if lv is not None and len(lv) <= 16:
        seq, hop = _analyze_fsk(f, lv, fs, pw)
        lvs = np.sort(lv)
        L = len(lvs)
        hops_distinct = len(set(seq))
        spacing = float(np.median(np.diff(lvs)))
        equal_sp = np.all(np.abs(np.diff(lvs) - spacing) < 0.2 * spacing)
        if L == len(seq) and hops_distinct == L and equal_sp and L >= 4 and _is_costas(seq):
            name = f"FSK Costas ({L} tông)"
        elif L == 2:
            name = "FSK 2 mức (BFSK)"
        else:
            name = f"FSK {L} mức (MFSK)"
        res.update(family="FSK", name=name, conf=0.9, levels=lvs)
        res["params"] = {
            "Số mức tần số": (L, ""), "Tần số các mức": (lvs.tolist(), "Hz"),
            "Khoảng cách mức": (spacing, "Hz"), "Dải tần tổng (span)": (float(lvs[-1] - lvs[0]), "Hz"),
            "Độ rộng bước nhảy": (hop, "s"), "Số bước nhảy": (len(seq), ""),
            "Chuỗi nhảy tần (chỉ số mức)": (seq, ""),
            "Tần số trung tâm": (float(0.5 * (lvs[0] + lvs[-1]) + ob.get("_shift", 0.0)), "Hz"),
        }
        return res
    # tuyến tính?
    p1 = np.polyfit(t, f, 1)
    resid = f - np.polyval(p1, t)
    # phần dư làm trơn: nhiễu bị triệt, chỉ còn sai lệch hệ thống so với đường thẳng
    rel = float(np.std(uniform_filter1d(resid, max(5, len(f) // 10), mode="nearest")) / span)
    # đếm cực trị nổi bật
    sm = uniform_filter1d(f, max(5, len(f) // 14), mode="nearest")
    pk, _ = find_peaks(sm, prominence=0.3 * span)
    vl, _ = find_peaks(-sm, prominence=0.3 * span)
    n_ext = len(pk) + len(vl)
    res["rel_lin"] = rel
    res["n_ext"] = n_ext
    center = float(np.polyval(p1, t[len(t) // 2]))
    if n_ext >= 2:
        # SFM: bình phương tối thiểu tại tần số điều chế tìm bằng FFT
        d = f - f.mean()
        nf = 1 << int(np.ceil(np.log2(len(d) * 16)))
        S = np.abs(np.fft.rfft(d * np.hanning(len(d)), nf))
        S[0] = 0
        fm = float(np.argmax(S[: nf // 4]) * fs / nf)
        A = np.stack([np.cos(2 * np.pi * fm * t), np.sin(2 * np.pi * fm * t), np.ones_like(t)], 1)
        co, *_ = np.linalg.lstsq(A, f, rcond=None)
        dev = float(np.hypot(co[0], co[1]))
        res.update(family="SFM", name="SFM – điều tần hình sin", conf=_clip01(0.6 + 0.1 * n_ext))
        res["params"] = {
            "Tần số điều chế fm": (fm, "Hz"), "Độ lệch tần cực đại Δf": (dev, "Hz"),
            "Chỉ số điều chế β = Δf/fm": (dev / fm if fm > 0 else 0.0, ""),
            "Số chu kỳ điều chế/xung": (fm * pw, ""),
            "Băng thông (Carson 2(Δf+fm))": (2 * (dev + fm), "Hz"),
            "Tần số trung tâm": (float(co[2]), "Hz"),
        }
    elif rel < 0.015:
        k = float(p1[0])
        bw = abs(k) * pw
        res.update(family="LFM", name="LFM – tăng tần (up-chirp)" if k > 0 else "LFM – giảm tần (down-chirp)",
                   conf=_clip01(1.0 - rel / 0.015 * 0.5))
        res["params"] = {
            "Tốc độ quét tần k": (k, "Hz/s"), "Băng thông B = |k|·τ": (bw, "Hz"),
            "Tích B·τ (hệ số nén)": (bw * pw, ""), "Hướng quét": ("tăng" if k > 0 else "giảm", ""),
            "Tần số trung tâm": (center, "Hz"),
            "Sai số tuyến tính (rms/B)": (rel, ""),
            "Độ phân giải cự ly ≈ 1/B": (1.0 / bw if bw > 0 else 0.0, "s"),
        }
    else:
        slope = np.gradient(sm, t)
        mid = slope[len(slope) // 3: 2 * len(slope) // 3]
        ends = np.concatenate([slope[: len(slope) // 6], slope[-len(slope) // 6:]])
        ratio = float(np.mean(np.abs(ends)) / max(np.mean(np.abs(mid)), 1e-9))
        res.update(family="NLFM", name="NLFM – điều tần phi tuyến đơn điệu",
                   conf=_clip01(0.5 + rel * 8))
        res["params"] = {
            "Băng thông B (P98–P2)": (span, "Hz"), "Tích B·τ": (span * pw, ""),
            "Độ phi tuyến (rms/B)": (rel, ""),
            "Tỉ số độ dốc cuối/giữa": (ratio, ""),
            "Hướng": ("tăng" if f[-1] > f[0] else "giảm", ""),
            "Tần số trung tâm": (center, "Hz"),
        }
    return res


# ----------------------------------------------------------------------------
# Nhánh điều pha
# ----------------------------------------------------------------------------
def _find_chip_period(J, N):
    """Tìm chu kỳ chip Tc (mẫu) và pha lưới từ vị trí các điểm nhảy pha."""
    J = np.asarray(J, float)
    t_min, t_max = 5.0, N / 3.0
    cands, t = [], t_min
    while t < t_max:
        cands.append(t)
        t += max(0.02 * t * t / N, 0.002)
    cands = np.array(cands)
    sc = np.abs(np.exp(2j * np.pi * J[None, :] / cands[:, None]).sum(axis=1)) / len(J)
    best = sc.max()
    pk, _ = find_peaks(np.concatenate([[0], sc, [0]]), height=0.9 * best)
    pk = pk - 1
    pk = pk[(pk >= 0) & (pk < len(cands))]
    if len(pk) == 0:
        pk = np.array([int(np.argmax(sc))])
    tc = float(cands[pk[-1]])  # chu kỳ lớn nhất mà vẫn khớp
    # tinh chỉnh
    fine = np.linspace(tc * 0.99, tc * 1.01, 401)
    s2 = np.abs(np.exp(2j * np.pi * J[None, :] / fine[:, None]).sum(axis=1))
    tc = float(fine[int(np.argmax(s2))])
    off = float(np.angle(np.exp(2j * np.pi * J / tc).sum()) * tc / (2 * np.pi))
    return tc, off, float(sc[pk[-1]])


def _lattice(delta):
    """Tìm M nhỏ nhất ∈ {2,4,8,16} sao cho sai phân pha nằm trên mạng 2π/M."""
    for M in (2, 4, 8, 16):
        b = np.angle(np.mean(np.exp(1j * M * delta))) / M
        step = 2 * np.pi / M
        r = _wrap(delta - b)
        r = r - step * np.round(r / step)
        rms = float(np.sqrt(np.mean(r ** 2)))
        if rms < min(0.4, 0.17 * step) and np.abs(np.mean(np.exp(1j * M * delta))) > 0.6:
            return M, float(b), rms
    return None, 0.0, 0.0


def _identify_binary(bits):
    n = len(bits)
    b = np.asarray(bits, float)
    if n in BARKER:
        ref = np.array(BARKER[n], float)
        for cand in (ref, ref[::-1]):
            if np.all(b == cand) or np.all(b == -cand):
                return f"Barker-{n}"
    if n in (7, 15, 31, 63, 127):
        ac = np.array([np.sum(b * np.roll(b, k)) for k in range(1, n)])
        if np.all(ac == -1):
            return f"chuỗi m (m-sequence) độ dài {n}"
    return f"mã nhị phân độ dài {n}"


def _psl_db(bits):
    b = np.asarray(bits, float)
    ac = np.correlate(b, b, "full")
    pk = ac[len(b) - 1]
    side = np.abs(np.delete(ac, len(b) - 1))
    return float(20 * np.log10(side.max() / pk)) if len(b) > 1 else 0.0


def _analyze_psk(y, fs, tr, pw, ob):
    N = len(y)
    res = {"family": "CW", "name": "Xung đơn tần", "params": {}, "conf": 0.0, "notes": []}
    d = np.angle(y[1:] * np.conj(y[:-1]))
    f0w = float(np.median(d[tr:-tr]))
    z = y * np.exp(-1j * f0w * np.arange(N))
    f0 = f0w * fs / (2 * np.pi)
    # điểm nhảy pha: so pha trung bình 3 mẫu trước/sau
    w = 3
    cs = np.concatenate([[0], np.cumsum(z)])
    n = np.arange(max(w, 4), N - max(w, 4))
    a = cs[n] - cs[n - w]
    b = cs[n + w] - cs[n]
    score = np.abs(np.angle(b * np.conj(a)))
    pk, _ = find_peaks(score, height=0.6, distance=3)
    J = n[pk] if len(pk) else np.array([])
    if len(J) < 3:
        res.update(conf=0.9 if len(J) == 0 else 0.5)
        res["params"] = {"Tần số sóng mang (so với tâm số hóa)": (f0 + 0.0, "Hz"),
                         "Số điểm nhảy pha": (int(len(J)), "")}
        res["f0"] = f0
        return res
    tc, off, strength = _find_chip_period(J, N)
    b0 = off % tc
    if b0 > 0.5 * tc:
        b0 -= tc
    nc = int(round((N - b0) / tc))
    edges = b0 + tc * np.arange(nc + 1)
    cm = np.empty(nc, complex)
    for k in range(nc):
        i0 = int(round(edges[k] + 0.25 * tc))
        i1 = int(round(edges[k] + 0.75 * tc))
        i0, i1 = max(0, min(N - 1, i0)), max(1, min(N, i1))
        if i1 <= i0:
            i1 = i0 + 1
        cm[k] = z[i0:i1].mean()
    delta = np.angle(cm[1:] * np.conj(cm[:-1]))
    M, bias, rms = _lattice(delta)
    base = {"Độ rộng chip Tc": (tc / fs, "s"), "Số chip Nc": (nc, ""),
            "Tốc độ chip 1/Tc (≈ băng thông)": (fs / tc, "Hz"),
            "Hệ số nén ≈ Nc": (nc, ""), "Tần số sóng mang": (f0, "Hz"),
            "Số điểm nhảy pha dò được": (int(len(J)), "")}
    res["chip_edges"] = edges
    res["f0"] = f0
    res["cm"] = cm
    res["z"] = z
    # ---- BPSK
    if M == 2:
        dd = _wrap(delta - bias)
        s = np.ones(nc)
        for k in range(nc - 1):
            s[k + 1] = s[k] * (1 if np.cos(dd[k]) > 0 else -1)
        code = s.astype(int)
        ident = _identify_binary(code)
        res.update(family="BPSK", name=f"BPSK – {ident}", conf=_clip01(1.0 - rms / 0.4))
        base.update({"Mã nhận dạng": (ident, ""),
                     "Chuỗi mã (±1)": (code.tolist(), ""),
                     "PSL tự tương quan": (_psl_db(code), "dB")})
        res["params"] = base
        return res
    # ---- cấu trúc bậc hai: P3/P4 và Frank/P1
    ud = np.unwrap(delta)
    kk = np.arange(len(ud))
    slope, icpt = np.polyfit(kk, ud, 1)
    lin_res = float(np.std(ud - (slope * kk + icpt)))
    d2 = _wrap(np.diff(delta))
    Nsq = int(round(np.sqrt(nc)))
    is_square = Nsq * Nsq == nc and Nsq >= 3
    # Frank/P1: Δ² = 0 ngoại trừ một bước 2π/N mỗi N chip (tần số bậc thang đều đặn)
    frank = False
    if is_square:
        ev = np.where(np.abs(d2) > 0.5 * 2 * np.pi / Nsq)[0]
        sp = np.diff(ev)
        frank = bool(Nsq - 3 <= len(ev) <= Nsq and len(sp) >= 1
                     and np.mean(np.abs(sp - Nsq) <= 1) >= 0.7)
    if frank:
        first_group = delta[: max(1, Nsq - 2)]
        is_frank = bool(np.all(np.abs(_wrap(first_group - np.median(first_group))) < 0.5)
                        and abs(_wrap(np.median(first_group))) < 0.5)
        nm = "Frank" if is_frank else "P1"
        res.update(family="FRANK_P1", name=f"Mã đa pha {nm} (N={Nsq}, {nc} chip)", conf=0.85)
        base.update({"Biến thể": (nm, ""), "N (số bước tần/số mẫu mỗi nhóm)": (Nsq, ""),
                     "Số mức pha": (Nsq, ""), "Bước pha cơ sở 2π/N": (2 * np.pi / Nsq, "rad")})
        res["params"] = base
        return res
    ratio = abs(slope) * nc / (2 * np.pi)
    if len(ud) >= 6 and abs(ratio - 1.0) < 0.25 and lin_res < 0.5:
        res.update(family="P3_P4", name=f"Mã đa pha P3/P4 ({nc} chip)", conf=_clip01(1 - lin_res / 0.5 * 0.5))
        base.update({"Độ cong pha (rad/chip²)": (float(slope), "rad"),
                     "Tần số chip dịch dần": ("tăng" if slope > 0 else "giảm", "")})
        res["params"] = base
        res["notes"].append("P3 và P4 chỉ khác nhau một lượng dịch tần bằng nửa tốc độ chip; "
                            "cần tham chiếu sóng mang tuyệt đối để phân biệt.")
        return res
    if M == 4:
        idx = np.round(_wrap(np.angle(cm * np.conj(cm[0]))) / (np.pi / 2)).astype(int) % 4
        res.update(family="QPSK", name=f"Điều pha 4 mức (QPSK), {nc} chip", conf=_clip01(1 - rms / 0.27))
        base.update({"Số mức pha": (4, ""), "Chuỗi pha (×π/2)": (idx.tolist(), "")})
        res["params"] = base
        return res
    if M is not None:
        res.update(family="UNKNOWN", name=f"Điều pha {M} mức, {nc} chip", conf=0.4)
        base.update({"Số mức pha": (M, "")})
        res["params"] = base
        return res
    res.update(family="UNKNOWN", name="Điều pha không xác định", conf=0.2)
    res["params"] = base
    return res


# ----------------------------------------------------------------------------
# Điểm vào
# ----------------------------------------------------------------------------
def analyze_pulse(x: np.ndarray, info: dsp.PulseInfo, fs: float, noise_model=None) -> PulseResult:
    pad = 48
    a = max(0, info.start - pad)
    b = min(len(x), info.stop + pad)
    seg_raw = x[info.start:info.stop]
    ob = dsp.occupied_band(seg_raw, fs, noise_model)
    ext = dsp.band_filter(x[a:b], fs, ob["f_lo"], ob["f_hi"])
    y = ext[info.start - a: info.start - a + len(seg_raw)]
    n = len(y)
    tr = max(8, int(0.05 * n))
    f_inst = dsp.inst_freq(y, fs)
    f_mid = f_inst[tr:-tr]
    R = float(np.subtract(*np.percentile(f_mid, [95, 5])))
    Bh = max(ob["bw"], 1e-9)
    pw = info.pw
    if R / Bh > 0.35 and R > 2.0 / pw:
        r = _analyze_fm(y, f_inst, fs, ob, tr, R, pw)
        branch = "FM"
    else:
        r = _analyze_psk(y, fs, max(8, int(0.02 * n)), pw, ob)
        branch = "PSK/CW"
    fam = r["family"]
    params = dict(r["params"])
    if fam == "CW":
        params = {"Tần số sóng mang (so với tâm số hóa)": (float(np.median(f_mid)), "Hz"),
                  "Băng thông chiếm dụng (xấp xỉ 1/τ)": (ob["bw"], "Hz")}
        r["name"] = FAMILY_NAMES["CW"]
        r["conf"] = _clip01(1.0 - R / Bh / 0.35 * 0.5)
    pr = PulseResult(info=info, family=fam, name=r["name"] or FAMILY_NAMES.get(fam, fam),
                     params={}, confidence=float(r["conf"]), notes=list(r.get("notes", [])),
                     y=y, f_inst=f_inst, band=ob, chip_edges=r.get("chip_edges"),
                     levels=r.get("levels"))
    pr.params["Biên độ"] = (info.amplitude, "")
    pr.params["Độ rộng xung PW"] = (info.pw, "s")
    pr.params["SNR / mẫu"] = (info.snr_db, "dB")
    pr.params["Băng thông chiếm dụng (>noise)"] = (ob["bw"], "Hz")
    pr.params["Tần số tâm phổ"] = (ob["center"], "Hz")
    pr.params["Bậc điều chế R/B_h"] = (R / Bh, "")
    pr.params.update(params)
    # pha đã bỏ sóng mang trung bình để vẽ
    ph = np.unwrap(np.angle(y))
    k = np.polyfit(np.arange(n), ph, 1)
    pr.phase = ph - np.polyval(k, np.arange(n)) if fam in ("BPSK", "QPSK", "FRANK_P1", "P3_P4", "CW") else ph
    pr.params["_branch"] = (branch, "")
    return pr
