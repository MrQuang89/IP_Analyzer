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
    jobs += [(m, 15, "real") for m in ("CW", "LFM_UP", "BPSK_BARKER13", "FRANK", "COSTAS")]
    for mod, snr, fmt in jobs:
        pw = rng.uniform(8e-6, 15e-6)
        pri = rng.uniform(40e-6, 60e-6)
        bw = rng.uniform(8e6, 25e6) if mod not in ("CW",) else 0.0
        foff = rng.uniform(-6e6, 6e6)
        smp, meta = signals.make_record(mod, fs=100e6, pw=pw, pri=pri, n_pulses=6, snr_db=snr,
                                        f_off=foff, bw=bw or 10e6, fmt=fmt,
                                        jitter=0.0, seed=int(rng.integers(1 << 30)))
        name = f"{mod}_snr{snr}" + ("_realIF" if fmt == "real" else "")
        recio.save_record(os.path.join(out, name), smp, meta)
        n += 1
        if verbose:
            print(f"  {name}: {len(smp)} mẫu")
    return n


def evaluate_dir(path: str, verbose=True):
    rows, ok = [], 0
    files = sorted(glob.glob(os.path.join(path, "*.json")))
    for jf in files:
        x, meta = recio.load_record(jf[:-5] + ".bin")
        rr = analyzer.analyze_record(x, meta["fs"], meta)
        truth = meta.get("truth", {}).get("family", "?")
        pulses_ok = sum(p.family == truth for p in rr.pulses)
        good = pulses_ok == len(rr.pulses) > 0
        ok += good
        rows.append((os.path.basename(jf)[:-5], truth, rr.family, rr.name, pulses_ok, len(rr.pulses), good))
        if verbose:
            print(f"{'OK ' if good else 'ERR'} {rows[-1][0]:32s} thật={truth:9s} đoán={rr.family:9s} {pulses_ok}/{len(rr.pulses)}  {rr.name}")
    if verbose:
        print(f"Chính xác: {ok}/{len(files)}")
    return rows, ok, len(files)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ip_analyzer", description="IP Analyzer – phân tích điều chế nội xung radar")
    sub = ap.add_subparsers(dest="cmd")
    g = sub.add_parser("generate", help="sinh bộ dữ liệu giả lập")
    g.add_argument("--out", default="data")
    g.add_argument("--seed", type=int, default=2024)
    a = sub.add_parser("analyze", help="phân tích một file .bin/.npy")
    a.add_argument("file")
    a.add_argument("--fs", type=float)
    a.add_argument("--json", action="store_true")
    e = sub.add_parser("evaluate", help="đánh giá độ chính xác trên thư mục dữ liệu")
    e.add_argument("dir", nargs="?", default="data")
    sub.add_parser("gui", help="mở giao diện (mặc định)")
    args = ap.parse_args(argv)
    if args.cmd == "generate":
        print(f"Đã sinh {generate_dataset(args.out, seed=args.seed)} bản ghi vào {args.out}")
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
