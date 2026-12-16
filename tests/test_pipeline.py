import numpy as np
import pytest

from ip_analyzer import signals, analyzer, recio


def _run(mod, snr, seed, fmt="iq", tmp_path=None, **kw):
    smp, meta = signals.make_record(mod, snr_db=snr, seed=seed, fmt=fmt, f_off=1.5e6, **kw)
    base = str(tmp_path / f"{mod}_{seed}")
    recio.save_record(base, smp, meta)
    x, m = recio.load_record(base + ".bin")
    return analyzer.analyze_record(x, m["fs"], m), meta


@pytest.mark.parametrize("mod", signals.MOD_KEYS)
@pytest.mark.parametrize("snr", [12, 20])
def test_family_classification(mod, snr, tmp_path):
    rr, meta = _run(mod, snr, seed=11, tmp_path=tmp_path, bw=14e6)
    assert len(rr.pulses) == 6
    truth = signals.MOD_INFO[mod][1]
    assert all(p.family == truth for p in rr.pulses), [p.name for p in rr.pulses]


@pytest.mark.parametrize("mod", ["CW", "LFM_UP", "BPSK_BARKER13", "FRANK", "COSTAS"])
def test_real_if(mod, tmp_path):
    rr, _ = _run(mod, 15, 3, fmt="real", tmp_path=tmp_path, bw=12e6)
    assert rr.family == signals.MOD_INFO[mod][1]


def test_lfm_parameters(tmp_path):
    rr, meta = _run("LFM_UP", 20, 5, tmp_path=tmp_path, bw=12e6)
    p = rr.pulses[0]
    assert abs(p.params["Băng thông B = |k|·τ"][0] / 12e6 - 1) < 0.03
    assert abs(rr.pri_stats["mean"] / meta["pri"] - 1) < 1e-3


def test_barker_code(tmp_path):
    rr, _ = _run("BPSK_BARKER13", 15, 2, tmp_path=tmp_path)
    assert rr.name.endswith("Barker-13")
    code = rr.pulses[0].params["Chuỗi mã (±1)"][0]
    assert code == signals.BARKER[13] or code == [-c for c in signals.BARKER[13]]


def test_costas_hops(tmp_path):
    rr, _ = _run("COSTAS", 15, 2, tmp_path=tmp_path, bw=12e6)
    assert "Costas" in rr.name
    assert rr.pulses[0].params["Số bước nhảy"][0] == 6


def test_noise_only_has_no_pulses():
    rng = np.random.default_rng(0)
    x = 0.05 * (rng.standard_normal(20000) + 1j * rng.standard_normal(20000))
    rr = analyzer.analyze_record(x, 100e6)
    assert rr.pulses == []


def _rec(mod, **kw):
    smp, meta = signals.make_record(mod, snr_db=15, seed=3, f_off=2e6, bw=12e6)
    x = (smp[:, 0] + 1j * smp[:, 1]) / 2048
    return analyzer.analyze_record(x, meta["fs"], meta, **kw)


def test_manual_force_family():
    from ip_analyzer.classify import Options
    assert _rec("NLFM", opt=Options(family="LFM")).family == "LFM"
    assert _rec("LFM_UP", opt=Options(family="NLFM")).family == "NLFM"
    rr = _rec("COSTAS", opt=Options(family="FSK", fsk_levels=4))
    assert rr.pulses[0].params["Số mức tần số"][0] == 4
    assert _rec("QPSK", opt=Options(family="BPSK")).family == "BPSK"
    assert _rec("BPSK_MSEQ31", opt=Options(chip=10e-6 / 31)).family == "BPSK"


def test_manual_defaults_equal_auto():
    from ip_analyzer.classify import Options
    assert _rec("SFM", opt=Options()).family == _rec("SFM").family == "SFM"
