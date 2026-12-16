"""Đọc/ghi bản ghi tín hiệu số hóa.

Định dạng chuẩn: <tên>.bin (int16 little-endian; IQ xen kẽ I,Q,I,Q... hoặc thực)
kèm <tên>.json (siêu dữ liệu: fs, format, if_freq, adc_bits, ...).
Cũng đọc được .npy (complex hoặc thực) với fs do người dùng cung cấp.
"""
from __future__ import annotations

import json
import os

import numpy as np
from scipy.signal import hilbert


def save_record(base: str, samples: np.ndarray, meta: dict) -> tuple[str, str]:
    base = os.path.splitext(base)[0]
    samples.astype("<i2").tofile(base + ".bin")
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    return base + ".bin", base + ".json"


def load_record(path: str, fs: float | None = None, fmt: str | None = None,
                if_freq: float | None = None, adc_bits: int = 12):
    """Trả (x phức băng gốc chuẩn hóa theo full-scale, meta)."""
    base, ext = os.path.splitext(path)
    meta: dict = {}
    jpath = base + ".json"
    if os.path.exists(jpath):
        with open(jpath, encoding="utf-8") as f:
            meta = json.load(f)
    if fs is not None:
        meta["fs"] = fs
    if fmt is not None:
        meta["format"] = fmt
    if if_freq is not None:
        meta["if_freq"] = if_freq
    meta.setdefault("adc_bits", adc_bits)
    if "fs" not in meta:
        raise ValueError("Thiếu tần số lấy mẫu fs (không có file .json đi kèm).")
    if ext.lower() == ".npy":
        arr = np.load(path)
        if np.iscomplexobj(arr):
            return arr.astype(complex), {**meta, "format": "iq_float"}
        raw = arr.astype(float)
        meta.setdefault("format", "real_int16")
        meta["_scale"] = 1.0
    else:
        meta.setdefault("format", "iq_int16")
        raw = np.fromfile(path, dtype="<i2")
        if meta["format"] == "iq_int16":
            raw = raw[: len(raw) // 2 * 2].reshape(-1, 2).astype(float)
    full = float(2 ** (meta["adc_bits"] - 1))
    if meta["format"] == "iq_int16":
        return (raw[:, 0] + 1j * raw[:, 1]) / full, meta
    if meta["format"] == "real_int16":
        f_if = meta.get("if_freq") or meta["fs"] / 4
        an = hilbert(raw / full)
        n = np.arange(len(an))
        return an * np.exp(-2j * np.pi * f_if * n / meta["fs"]), meta
    raise ValueError(f"Định dạng không hỗ trợ: {meta['format']}")
