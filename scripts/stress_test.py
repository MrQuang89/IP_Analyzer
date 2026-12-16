"""Thử độ bền phân loại dưới từng loại nhiễu/tạp nhiễu (mỗi loại ở một mức cố định).
Chạy: python scripts/stress_test.py [số lần/dạng]"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from ip_analyzer import signals as S, analyzer as A
from ip_analyzer.impairments import Impairments as I

CASES = {
    "Sạch (không nhiễu)": I(),
    "AWGN 15 dB (chuẩn)": I(snr_db=15),
    "Nhiễu hồng 1/f, 12 dB": I(snr_db=12, noise_color="pink"),
    "Nhiễu thông thấp ±10 MHz, 10 dB": I(snr_db=10, noise_color="lowpass", noise_bw=20e6),
    "AWGN 15 dB + đơn tần SIR 5 dB": I(snr_db=15, tone_sir_db=5, tone_freq=20e6),
    "AWGN 15 dB + băng hẹp SIR 12 dB": I(snr_db=15, nb_sir_db=12, nb_freq=-25e6, nb_bw=3e6),
    "AWGN 15 dB + nhiễu xung INR 10 dB": I(snr_db=15, impulse_inr_db=10, impulse_rate=3),
    "AWGN 15 dB + radar lạ SIR 5 dB": I(snr_db=15, spur_sir_db=5, spur_mod="LFM_UP", spur_freq=-30e6, spur_bw=8e6),
    "AWGN 15 dB + đa đường −8 dB": I(snr_db=15, echo_gain_db=-8, echo_delay=1.5e-6),
    "AWGN 15 dB + fading σ=2 dB": I(snr_db=15, fading_db=2),
    "AWGN 15 dB + nhiễu pha 0.02 rad/mẫu": I(snr_db=15, phase_noise=0.02),
    "AWGN 15 dB + I/Q lệch 1 dB/5°": I(snr_db=15, iq_gain_db=1, iq_phase_deg=5),
    "AWGN 15 dB + lệch DC 3%": I(snr_db=15, dc_offset=0.03),
    "AWGN 15 dB + ADC bão hòa ×1.6": I(snr_db=15, adc_drive=1.6),
}
if __name__ == "__main__":
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    print("| Điều kiện | Đúng (xung) | Họ sai nhiều nhất |")
    print("|---|---|---|")
    for name, imp in CASES.items():
        ok = tot = 0
        bad = {}
        for mod in S.MOD_KEYS:
            fam = S.MOD_INFO[mod][1]
            for t in range(trials):
                rng = np.random.default_rng(31 * t + 5)
                smp, meta = S.make_record(mod, pw=rng.uniform(8e-6, 15e-6), bw=rng.uniform(8e6, 25e6),
                                          f_off=rng.uniform(-6e6, 6e6), seed=int(rng.integers(1 << 30)),
                                          n_pulses=4, imp=imp)
                x = (smp[:, 0] + 1j * smp[:, 1]) / 2048
                rr = A.analyze_record(x, meta["fs"], meta)
                # ghép xung phát hiện với TOA thật (±2 µs); xung bị bỏ sót tính là sai, xung lạ bị bỏ qua
                for toa in meta["toas"]:
                    tot += 1
                    cand = [p for p in rr.pulses if abs(p.info.toa - toa) < 2e-6]
                    if cand and cand[0].family == fam:
                        ok += 1
                    else:
                        bad[fam] = bad.get(fam, 0) + 1
        worst = ", ".join(f"{k}×{v}" for k, v in sorted(bad.items(), key=lambda kv: -kv[1])[:3]) or "–"
        print(f"| {name} | {100 * ok / tot:.1f}% | {worst} |")
