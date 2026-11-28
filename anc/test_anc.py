"""Experiment B analysis checked against known answers.  .venv-eval/bin/python -m pytest anc"""
import json

import numpy as np
import pytest
from scipy import signal

from anc import analyze, dsp, simulate
from anc.takes import BAND, FS

rng = np.random.default_rng(0)


def test_deconvolve_recovers_pure_delay_and_gain():
    x = dsp.ess(20, 20_000, 2.0, FS)
    y = 0.5 * dsp.delay(np.concatenate([x, np.zeros(FS)]), 123)
    h = dsp.deconvolve(y, x, FS, 20, 20_000, 1000)
    assert dsp.peak_delay(h) == pytest.approx(123, abs=0.05)
    # Gain checked in band: the time-domain peak of a 20 Hz-20 kHz impulse is scaled by ~0.83.
    H = np.abs(np.fft.rfft(h, FS))                       # 1 Hz bins
    assert np.median(H[100:10_000]) == pytest.approx(0.5, rel=0.01)


def test_gcc_phat_band_limited_lag():
    n = dsp.bandpass(rng.standard_normal(10 * FS), FS, BAND)
    lag, _, _ = dsp.gcc_phat(n, dsp.delay(n, 96), FS, BAND, max_lag=0.02)   # 2.0 ms
    assert lag * 1e3 == pytest.approx(2.0, abs=0.05)


def test_coherence_ceiling_matches_snr():
    """d = x + independent noise 10 dB down (flat in band) -> γ² = 10/11, ceiling ≈ 10.4 dB."""
    x = dsp.bandpass(rng.standard_normal(60 * FS), FS, BAND)
    noise = dsp.bandpass(rng.standard_normal(60 * FS), FS, BAND) * 10 ** (-10 / 20)
    c = dsp.coherence_ceiling(x, x + noise, FS, BAND)
    assert c["band_ceiling_db"] == pytest.approx(10 * np.log10(11), abs=0.5)
    assert abs(c["band_ceiling_db"] - c["ceiling_at_half_nperseg_db"]) < 0.5


def test_phase_rotate_turns_cosine_into_sine():
    t = np.arange(FS) / FS
    z = dsp.phase_rotate(np.cos(2 * np.pi * 100 * t), 90)
    mid = slice(FS // 4, 3 * FS // 4)                    # away from Hilbert edge effects
    np.testing.assert_allclose(z[mid], np.sin(2 * np.pi * 100 * t)[mid], atol=1e-3)


def _plant(fs=2000, seconds=60):
    x = dsp.bandpass(rng.standard_normal(seconds * fs), fs, BAND)
    s = np.zeros(20); s[3] = 1.0; s[4] = 0.5                       # short secondary path
    p = np.zeros(30); p[12] = -0.8; p[13] = 0.3                    # primary lags enough to be causal
    d = signal.lfilter(p, 1, x)
    return x, d, s, fs


def test_fxlms_converges_below_90_and_diverges_above():
    x, d, s, fs = _plant()
    ok = dsp.fxlms(x, d, s, 32, 0.02, phase_error_deg=0)
    _, att = dsp.running_attenuation_db(d, ok["e"], fs, BAND, 5.0)
    assert att[-1] > 20                                  # noise-free, causal plant: deep cancellation
    bad = dsp.fxlms(x, d, s, 32, 0.02, phase_error_deg=120)
    assert np.isnan(bad["e"][-1])


def test_causal_bound_drops_when_delay_exceeds_lead():
    x, d, s, fs = _plant()
    b = dsp.causal_wiener_vs_delay(x, d, s, [0, 40], 32, fs, BAND)
    assert b[0]["attenuation_db"] > 20
    assert b[1]["attenuation_db"] < b[0]["attenuation_db"] - 10


@pytest.fixture(scope="module")
def sim_result(tmp_path_factory):
    d = tmp_path_factory.mktemp("sim")
    simulate.main(["--out", str(d / "session")])
    res = analyze.analyse(d / "session", d / "out", fxlms_seconds=60)
    return res, json.loads((d / "session" / "truth.json").read_text())


def test_end_to_end_recovers_simulated_truth(sim_result):
    r, t = sim_result
    assert r["roundtrip"]["mean_ms"] == pytest.approx(1e3 * t["roundtrip_samples"] / FS, abs=0.01)
    assert r["lead_ms"]["ir_onsets"] == pytest.approx(1e3 * t["primary_lead_s"], abs=0.2)
    assert r["lead_ms"]["gcc_phat"] == pytest.approx(1e3 * t["primary_lead_s"], abs=0.3)
    assert r["ir_onset_ms"]["stand→mic (S)"] == pytest.approx(1e3 * t["secondary_delay_s"], abs=0.2)
    # Ambient 10 dB below the primary at the mic -> ceiling ≈ 10 dB; airborne-only far lower.
    assert r["coherence"]["table"]["band_ceiling_db"] == pytest.approx(-t["ambient_rel_db"], abs=1.0)
    assert r["coherence"]["stand"]["band_ceiling_db"] < r["coherence"]["table"]["band_ceiling_db"] - 5
    # A causal controller cannot beat the non-causal ceiling (beyond estimation error),
    # and the interface round trip exceeds the lead time, so it loses most of the attenuation.
    assert r["attenuation_at_zero_delay_db"] <= r["coherence"]["table"]["band_ceiling_db"] + 0.5
    assert r["attenuation_at_roundtrip_db"] < r["attenuation_at_zero_delay_db"] - 5
    fx = r["fxlms"]["final_attenuation_db"]
    assert fx["phi=0"] is not None and fx["phi=0"] > 5
    assert fx["phi=100"] is None
