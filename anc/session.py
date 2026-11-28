"""Stimuli and session I/O for Experiment B.

A session directory holds one 2-channel WAV per take (ch0 = contact/in1, ch1 = mic/in2, recorded at
FS), the stimuli that were played (sweep.wav, noise.wav) and session.json (rig settings and notes).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from anc import dsp
from anc.takes import BAND, FS, FS_CTRL, NOISE_S, SILENCE_S, SWEEP, SWEEP_TAIL, Take

LEVEL = 10 ** (-12 / 20)          # stimulus peak, -12 dBFS (raise the speaker amp, not this)


def sweep() -> np.ndarray:
    return LEVEL * dsp.ess(SWEEP["f1"], SWEEP["f2"], SWEEP["duration"], FS)


def noise(seed: int = 1) -> np.ndarray:
    """Band-limited Gaussian noise in BAND, fixed seed, peak-normalised to LEVEL."""
    rng = np.random.default_rng(seed)
    x = dsp.bandpass(rng.standard_normal(int(NOISE_S * FS)), FS, BAND, order=8)
    n = int(0.05 * FS)                                    # 50 ms fades
    w = 0.5 - 0.5 * np.cos(np.pi * np.arange(n) / n)
    x[:n] *= w
    x[-n:] *= w[::-1]
    return LEVEL * x / np.max(np.abs(x))


def stimulus(take: Take) -> np.ndarray:
    """What out1 plays for a take, including the recorded tail after a sweep."""
    if take.stimulus == "silence":
        return np.zeros(int(SILENCE_S * FS))
    if take.stimulus == "sweep":
        return np.concatenate([sweep(), np.zeros(int(SWEEP_TAIL * FS))])
    return noise()


def write_stimuli(d: Path) -> None:
    sf.write(d / "sweep.wav", sweep(), FS, subtype="FLOAT")
    sf.write(d / "noise.wav", noise(), FS, subtype="FLOAT")


def load_take(d: Path, name: str) -> np.ndarray:
    """(n, 2) float64: column 0 contact (in1), column 1 mic (in2)."""
    x, fs = sf.read(d / f"{name}.wav", always_2d=True)
    if fs != FS:
        raise ValueError(f"{name}: {fs} Hz, expected {FS}")
    return x[:, :2].astype(np.float64)


def load_meta(d: Path) -> dict:
    p = d / "session.json"
    return json.loads(p.read_text()) if p.exists() else {}


def to_ctrl(x: np.ndarray) -> np.ndarray:
    """FS -> FS_CTRL, linear-phase anti-alias filter with its delay removed (zero-phase).

    The filter's cutoff (1 kHz, Nyquist of FS_CTRL) is well above BAND and its passband is flat
    there, so it leaves in-band content unchanged and gives the controller no look-ahead on the
    noise it cancels. The kernel is two-sided (scipy default: 481 taps at FS, ±5 ms span, main lobe
    ±0.5 ms); it only smears out-of-band content, which no controller can cancel anyway.
    """
    return signal.resample_poly(x, 1, FS // FS_CTRL, axis=0)
