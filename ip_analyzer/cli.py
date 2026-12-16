"""Dòng lệnh: sinh dữ liệu, phân tích 1 file, đánh giá cả thư mục, mở giao diện."""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np

from . import signals, recio, analyzer


def generate_dataset(out: str, snrs=(25, 15, 10), seed: int = 2024, verbose=True):
    """Sinh bộ dữ liệu mẫu: mỗi dạng điều chế × mỗi SNR (+ vài bản ghi trung tần thực)."""
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(seed)
    n = 0
    jobs = [(m, s, "iq") for m in signals.MOD_KEYS for s in snrs]
    jobs += [(m, snrs[0] if snrs[0] is None else 15, "real") for m in ("CW", "LFM_UP", "BPSK_BARKER13", "FRANK", "COSTAS")]
    for mod, snr, fmt in jobs:
        pw = rng.uniform(8e-6, 15e-6)
        pri = rng.uniform(40e-6, 60e-6)
        bw = rng.uniform(8e6, 25e6) if mod not in ("CW",) else 0.0
        foff = rng.uniform(-6e6, 6e6)
        smp, meta = signals.make_record(mod, fs=100e6, pw=pw, pri=pri, n_pulses=6, snr_db=snr,
                                        f_off=foff, bw=bw or 10e6, fmt=fmt,
                                        jitter=0.0, seed=int(rng.integers(1 << 30)))
        name = (f"{mod}_clean" if snr is None else f"{mod}_snr{snr}") + ("_realIF" if fmt == "real" else "")
        recio.save_record(os.path.join(out, name), smp, meta)
        n += 1
        if verbose:
            print(f"  {name}: {len(smp)} mẫu")
    return n


def random_impairments(rng):
    """Tổ hợp ngẫu nhiên 2–3 loại nhiễu/méo mức vừa phải (cho bộ dữ liệu 'khó')."""
    from .impairments import Impairments
    imp = Impairments(snr_db=float(rng.uniform(10, 16)),
                      noise_color=str(rng.choice(["white", "white", "pink", "lowpass"])),
                      noise_bw=float(rng.uniform(30e6, 50e6)))
    pool = ["tone", "nb", "impulse", "spur", "fading", "phase", "iq", "dc"]
    for k in rng.choice(pool, size=int(rng.integers(1, 3)), replace=False):
        if k == "tone":
            imp.tone_sir_db, imp.tone_freq = float(rng.uniform(5, 12)), float(rng.choice([-1, 1]) * rng.uniform(15e6, 30e6))
        elif k == "nb":
            imp.nb_sir_db, imp.nb_freq, imp.nb_bw = float(rng.uniform(10, 16)), float(rng.choice([-1, 1]) * rng.uniform(20e6, 35e6)), 3e6
        elif k == "impulse":
            imp.impulse_inr_db, imp.impulse_rate = float(rng.uniform(5, 12)), float(rng.uniform(1, 4))
        elif k == "spur":
            imp.spur_sir_db = float(rng.uniform(8, 14))
            imp.spur_mod = str(rng.choice(["LFM_UP", "CW", "BPSK_BARKER13"]))
            imp.spur_freq = float(rng.choice([-1, 1]) * rng.uniform(25e6, 38e6))
            imp.spur_bw, imp.spur_pw, imp.spur_pri = 6e6, 4e-6, float(rng.uniform(25e-6, 37e-6))
        elif k == "fading":
            imp.fading_db = float(rng.uniform(1, 3))
        elif k == "phase":
            imp.phase_noise = float(rng.uniform(0.005, 0.03))
        elif k == "iq":
            imp.iq_gain_db, imp.iq_phase_deg = float(rng.uniform(0.3, 1.5)), float(rng.uniform(2, 7))
        elif k == "dc":
            imp.dc_offset = float(rng.uniform(0.01, 0.04))
    return imp


def generate_hard_dataset(out: str, per_mod: int = 2, seed: int = 7, verbose=True):
    """Bộ dữ liệu 'khó': mỗi dạng điều chế × per_mod bản ghi với tổ hợp nhiễu/méo ngẫu nhiên."""
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(seed)
    n = 0
    for mod in signals.MOD_KEYS:
        for k in range(per_mod):
            imp = random_impairments(rng)
            smp, meta = signals.make_record(
                mod, pw=rng.uniform(8e-6, 15e-6), pri=rng.uniform(40e-6, 60e-6), n_pulses=6,
                bw=rng.uniform(8e6, 25e6) if mod != "CW" else 10e6, f_off=rng.uniform(-6e6, 6e6),
                seed=int(rng.integers(1 << 30)), imp=imp)
            name = f"{mod}_hard{k + 1}"
            recio.save_record(os.path.join(out, name), smp, meta)
            n += 1
            if verbose:
                print(f"  {name}: {'; '.join(imp.active())}")
    return n


def evaluate_dir(path: str, verbose=True):
    rows, ok = [], 0
    files = sorted(glob.glob(os.path.join(path, "*.json")))
    for jf in files:
        x, meta = recio.load_record(jf[:-5] + ".bin")
        rr = analyzer.analyze_record(x, meta["fs"], meta)
        truth = meta.get("truth", {}).get("family", "?")
        pulses_ok, n_truth, extra = analyzer.score_against_truth(rr, meta)
        good = pulses_ok == n_truth > 0
        ok += good
        rows.append((os.path.basename(jf)[:-5], truth, rr.family, rr.name, pulses_ok, n_truth, good))
        if verbose:
            ex = f"  (+{extra} xung lạ)" if extra else ""
            print(f"{'OK ' if good else 'ERR'} {rows[-1][0]:32s} thật={truth:9s} đoán={rr.family:9s} {pulses_ok}/{n_truth}{ex}  {rr.name}")
    if verbose:
        print(f"Chính xác: {ok}/{len(files)}")
    return rows, ok, len(files)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ip_analyzer", description="IP Analyzer – phân tích điều chế nội xung radar")
    sub = ap.add_subparsers(dest="cmd")
    g = sub.add_parser("generate", help="sinh bộ dữ liệu giả lập")
    g.add_argument("--out", default="data")
    g.add_argument("--seed", type=int, default=2024)
    g.add_argument("--hard", action="store_true", help="sinh bộ dữ liệu khó (trộn nhiễu/méo ngẫu nhiên)")
    g.add_argument("--clean", action="store_true", help="sinh bộ dữ liệu sạch (không nhiễu)")
    d = sub.add_parser("degrade", help="trộn nhiễu vào một bản ghi sạch")
    d.add_argument("file")
    d.add_argument("out")
    d.add_argument("--snr", type=float, help="nhiễu nền AWGN (dB)")
    d.add_argument("--color", default="white", choices=["white", "pink", "lowpass"])
    d.add_argument("--tone-sir", type=float, help="nhiễu đơn tần: SIR dB")
    d.add_argument("--tone-freq", type=float, default=20e6)
    d.add_argument("--nb-sir", type=float, help="nhiễu băng hẹp: SIR dB")
    d.add_argument("--impulse-inr", type=float, help="nhiễu xung: INR dB")
    d.add_argument("--spur-sir", type=float, help="xung radar lạ: SIR dB")
    d.add_argument("--echo", type=float, help="đa đường: biên độ tương đối dB")
    d.add_argument("--fading", type=float, default=0.0)
    d.add_argument("--phase-noise", type=float, default=0.0, help="rad/mẫu")
    d.add_argument("--iq-gain", type=float, default=0.0)
    d.add_argument("--iq-phase", type=float, default=0.0)
    d.add_argument("--dc", type=float, default=0.0, help="phần của full-scale, vd 0.03")
    d.add_argument("--seed", type=int, default=1)
    a = sub.add_parser("analyze", help="phân tích một file .bin/.npy")
    a.add_argument("file")
    a.add_argument("--fs", type=float)
    a.add_argument("--json", action="store_true")
    e = sub.add_parser("evaluate", help="đánh giá độ chính xác trên thư mục dữ liệu")
    e.add_argument("dir", nargs="?", default="data")
    sub.add_parser("gui", help="mở giao diện (mặc định)")
    args = ap.parse_args(argv)
    if args.cmd == "generate":
        if args.hard:
            print(f"Đã sinh {generate_hard_dataset(args.out, seed=args.seed)} bản ghi khó vào {args.out}")
        else:
            print(f"Đã sinh {generate_dataset(args.out, seed=args.seed, snrs=(None,) if args.clean else (25, 15, 10))} bản ghi vào {args.out}")
    elif args.cmd == "degrade":
        from .impairments import Impairments, degrade_record, quantize_iq
        x, meta = recio.load_record(args.file)
        imp = Impairments(snr_db=args.snr, noise_color=args.color, tone_sir_db=args.tone_sir, tone_freq=args.tone_freq,
                          nb_sir_db=args.nb_sir, impulse_inr_db=args.impulse_inr, spur_sir_db=args.spur_sir,
                          echo_gain_db=args.echo, fading_db=args.fading, phase_noise=args.phase_noise,
                          iq_gain_db=args.iq_gain, iq_phase_deg=args.iq_phase, dc_offset=args.dc)
        y = degrade_record(x, meta["fs"], imp, seed=args.seed)
        meta.update(format="iq_int16", adc_bits=12, if_freq=0.0, impairments=imp.to_dict(), clean=False,
                    source=os.path.basename(args.file), snr_db=imp.snr_db)
        recio.save_record(args.out, quantize_iq(y, 12), meta)
        print("Đã trộn:", "; ".join(imp.active()) or "(không có gì)", "->", args.out)
    elif args.cmd == "analyze":
        x, meta = recio.load_record(args.file, fs=args.fs)
        rr = analyzer.analyze_record(x, meta["fs"], meta)
        if args.json:
            print(analyzer.to_json(rr))
        else:
            from .report import text_report
            print(text_report(rr))
    elif args.cmd == "evaluate":
        evaluate_dir(args.dir)
    else:
        from .gui.main_window import run
        run()


if __name__ == "__main__":
    main()
