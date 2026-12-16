"""Phân tích mức bản ghi: phát hiện xung, tham số chuỗi xung (TOA, PRI, PW), phân loại từng xung."""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from . import dsp
from .classify import PulseResult, analyze_pulse, FAMILY_NAMES, Options


@dataclass
class RecordResult:
    fs: float
    n_samples: int
    noise_power: float
    pulses: list[PulseResult] = field(default_factory=list)
    family: str = "UNKNOWN"
    name: str = ""
    pri_stats: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)


def pri_analysis(toas: np.ndarray) -> dict:
    if len(toas) < 2:
        return {}
    d = np.diff(toas)
    mean = float(d.mean())
    jit = float(d.std() / mean) if mean else 0.0
    if jit < 0.005:
        kind = "PRI cố định"
    else:
        kind = "PRI jitter/stagger"
        for L in (2, 3, 4, 5, 6):
            if len(d) >= 2 * L:
                pat = d[:L]
                if np.all(np.abs(d[: len(d) // L * L].reshape(-1, L) - pat) < 0.01 * mean):
                    kind = f"PRI stagger (chu kỳ {L})"
                    break
    return {"mean": mean, "std": float(d.std()), "jitter": jit, "kind": kind,
            "prf": 1.0 / mean if mean else 0.0}


def analyze_record(x: np.ndarray, fs: float, meta: dict | None = None,
                   opt: Options | None = None) -> RecordResult:
    opt = opt or Options()
    pulses, noise = dsp.detect_pulses(x, fs, thr_frac=opt.det_frac)
    rr = RecordResult(fs=fs, n_samples=len(x), noise_power=noise, meta=meta or {})
    nm = dsp.NoiseModel(x, fs, pulses)
    for p in pulses:
        rr.pulses.append(analyze_pulse(x, p, fs, nm if nm.gaps else None, opt))
    if rr.pulses:
        votes = Counter(p.family for p in rr.pulses)
        rr.family = votes.most_common(1)[0][0]
        names = Counter(p.name for p in rr.pulses if p.family == rr.family)
        rr.name = names.most_common(1)[0][0]
        rr.pri_stats = pri_analysis(np.array([p.toa for p in pulses]))
    return rr


def score_against_truth(rr: RecordResult, meta: dict, tol: float = 2e-6):
    """Chấm điểm theo TOA thật: (xung truth đúng họ, tổng xung truth, số xung lạ phát hiện thêm)."""
    truth = meta.get("truth", {}).get("family")
    toas = meta.get("toas")
    if not truth or not toas:
        n = len(rr.pulses)
        return sum(p.family == truth for p in rr.pulses), n, 0
    ok = 0
    used = set()
    for t in toas:
        c = [i for i, p in enumerate(rr.pulses) if abs(p.info.toa - t) < tol]
        if c:
            used.add(c[0])
            ok += rr.pulses[c[0]].family == truth
    return ok, len(toas), len(rr.pulses) - len(used)


def summary_dict(rr: RecordResult) -> dict:
    def conv(v):
        if isinstance(v, (np.floating, np.integer)):
            return v.item()
        if isinstance(v, np.ndarray):
            return v.tolist()
        return v

    out = {"fs": rr.fs, "n_samples": rr.n_samples, "family": rr.family,
           "family_name": FAMILY_NAMES.get(rr.family, rr.family), "name": rr.name,
           "pri": rr.pri_stats, "pulses": []}
    for p in rr.pulses:
        out["pulses"].append({
            "toa": p.info.toa, "pw": p.info.pw, "family": p.family, "name": p.name,
            "confidence": p.confidence,
            "params": {k: [conv(v), u] for k, (v, u) in p.params.items() if not k.startswith("_")},
        })
    return out


def to_json(rr: RecordResult) -> str:
    return json.dumps(summary_dict(rr), ensure_ascii=False, indent=1, default=lambda o: o.item()
                      if hasattr(o, "item") else str(o))
