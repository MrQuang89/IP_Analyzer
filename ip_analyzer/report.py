"""Định dạng báo cáo văn bản và đơn vị kỹ thuật."""
from __future__ import annotations

import numpy as np

from .analyzer import RecordResult
from .classify import FAMILY_NAMES


def eng(v, unit=""):
    """Định dạng số theo tiền tố SI."""
    if isinstance(v, str):
        return v
    if isinstance(v, (list, tuple, np.ndarray)):
        if len(v) > 24:
            return "[" + ", ".join(eng(i, unit) if not isinstance(i, (int, np.integer)) else str(i) for i in list(v)[:24]) + ", …]"
        return "[" + ", ".join(eng(i, unit) if not isinstance(i, (int, np.integer)) else str(i) for i in v) + "]"
    if unit in ("", "dB", "rad") or v == 0:
        if isinstance(v, (int, np.integer)):
            return f"{v} {unit}".strip()
        return f"{v:.4g} {unit}".strip()
    for p, s in ((1e9, "G"), (1e6, "M"), (1e3, "k"), (1, ""), (1e-3, "m"), (1e-6, "µ"), (1e-9, "n")):
        if abs(v) >= p:
            return f"{v / p:.4g} {s}{unit}"
    return f"{v:.3g} {unit}"


def text_report(rr: RecordResult) -> str:
    L = [f"Tần số lấy mẫu: {eng(rr.fs, 'Hz')}   Số mẫu: {rr.n_samples}   Số xung: {len(rr.pulses)}",
         f"KẾT LUẬN: {FAMILY_NAMES.get(rr.family, rr.family)}  ->  {rr.name}"]
    if rr.pri_stats:
        s = rr.pri_stats
        L.append(f"PRI trung bình {eng(s['mean'], 's')}  (PRF {eng(s['prf'], 'Hz')}), jitter {s['jitter'] * 100:.2f}% – {s['kind']}")
    for i, p in enumerate(rr.pulses):
        L.append(f"\n--- Xung #{i + 1}: TOA {eng(p.info.toa, 's')}  PW {eng(p.info.pw, 's')}  "
                 f"-> {p.name} (tin cậy {p.confidence:.2f})")
        for k, (v, u) in p.params.items():
            if not k.startswith("_"):
                L.append(f"    {k:42s} {eng(v, u)}")
        for n in p.notes:
            L.append(f"    * {n}")
    return "\n".join(L)
