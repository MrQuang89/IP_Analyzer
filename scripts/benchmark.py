"""Thống kê độ chính xác phân loại theo họ điều chế và SNR (Monte-Carlo).
Chạy:  python scripts/benchmark.py [số lần/ô]"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from ip_analyzer import signals as S, analyzer as A

trials = int(sys.argv[1]) if len(sys.argv) > 1 else 6
snrs = [6, 8, 10, 15, 25]
fams = sorted({v[1] for v in S.MOD_INFO.values()})
acc = {(f, s): [0, 0] for f in fams for s in snrs}
for s in snrs:
    for mod in S.MOD_KEYS:
        fam = S.MOD_INFO[mod][1]
        for t in range(trials):
            rng = np.random.default_rng(1000 * t + 17)
            pw = rng.uniform(8e-6, 15e-6); bw = rng.uniform(8e6, 25e6); fo = rng.uniform(-6e6, 6e6)
            smp, meta = S.make_record(mod, pw=pw, bw=bw, f_off=fo, snr_db=s, seed=int(rng.integers(1 << 30)), n_pulses=4)
            x = (smp[:, 0] + 1j * smp[:, 1]) / 2048
            rr = A.analyze_record(x, meta["fs"], meta)
            n = 4
            ok = sum(p.family == fam for p in rr.pulses)
            acc[(fam, s)][0] += ok; acc[(fam, s)][1] += n
print("| Họ | " + " | ".join(f"{s} dB" for s in snrs) + " |")
print("|---|" + "---|" * len(snrs))
for f in fams:
    print(f"| {f} | " + " | ".join(f"{100*acc[(f,s)][0]/acc[(f,s)][1]:.0f}%" for s in snrs) + " |")
tot = [sum(acc[(f, s)][0] for f in fams) / sum(acc[(f, s)][1] for f in fams) for s in snrs]
print("| **Tổng** | " + " | ".join(f"**{100*t:.1f}%**" for t in tot) + " |")
