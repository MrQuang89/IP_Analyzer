import numpy as np
import pytest

from ip_analyzer import signals, analyzer, recio
from ip_analyzer.impairments import Impairments, degrade_record, quantize_iq


def _classify(mod, imp, seed=3):
    smp, meta = signals.make_record(mod, imp=imp, seed=seed, f_off=1e6, bw=12e6)
    x = (smp[:, 0] + 1j * smp[:, 1]) / 2048
    return analyzer.analyze_record(x, meta["fs"], meta), meta


@pytest.mark.parametrize("mod", signals.MOD_KEYS)
def test_clean_data(mod):
    rr, meta = _classify(mod, Impairments())
    assert meta["clean"] and meta["snr_db"] is None
    assert all(p.family == signals.MOD_INFO[mod][1] for p in rr.pulses) and len(rr.pulses) == 6


@pytest.mark.parametrize("imp", [
    Impairments(snr_db=15, noise_color="pink"),
    Impairments(snr_db=15, tone_sir_db=8, tone_freq=20e6),
    Impairments(snr_db=15, impulse_inr_db=10),
    Impairments(snr_db=15, fading_db=2, iq_gain_db=1, iq_phase_deg=4, dc_offset=0.02),
])
@pytest.mark.parametrize("mod", ["LFM_UP", "BPSK_BARKER13", "COSTAS"])
def test_with_impairments(mod, imp):
    rr, _ = _classify(mod, imp)
    assert rr.family == signals.MOD_INFO[mod][1]


def test_spurious_radar_detected_as_extra_pulses():
    imp = Impairments(snr_db=15, spur_sir_db=0, spur_mod="LFM_UP", spur_freq=-30e6, spur_bw=8e6)
    rr, meta = _classify("BPSK_BARKER13", imp)
    ok, n, extra = analyzer.score_against_truth(rr, meta)
    assert n == 6 and ok >= 4 and extra >= 1   # xung lạ phát hiện thêm; xung chồng lẫn có thể bị gộp


def test_impairments_roundtrip_and_meta():
    imp = Impairments(snr_db=7, tone_sir_db=3)
    _, meta = signals.make_record("CW", imp=imp)
    assert Impairments.from_dict(meta["impairments"]) == imp
    assert meta["impairments"]["tone_sir_db"] == 3


def test_degrade_clean_record_and_power_scaling():
    smp, meta = signals.make_record("LFM_UP", imp=Impairments(), seed=1)
    x = (smp[:, 0] + 1j * smp[:, 1]) / 2048
    y = degrade_record(x, meta["fs"], Impairments(snr_db=10), seed=2)
    noise = y - x
    gap = noise[: int(0.2 * 40e-6 * 100e6)]
    p_sig = np.mean(np.abs(x[x != 0][np.abs(x[x != 0]) > 0.2]) ** 2)
    assert abs(10 * np.log10(p_sig / np.mean(np.abs(gap) ** 2)) - 10) < 1.0
    q = quantize_iq(y, 12)
    assert q.shape == (len(y), 2) and q.dtype == np.int16


def test_adc_overdrive_clips():
    smp, _ = signals.make_record("CW", imp=Impairments(adc_drive=3.0))
    assert smp.max() == 2047 and smp.min() >= -2048
