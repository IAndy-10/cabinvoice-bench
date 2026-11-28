"""Synthetic Experiment B session with known ground truth.

Writes the same files record.py would (one 2-channel WAV per take + stimuli + session.json) plus
truth.json, so analyze.py and the tests can be checked against known delays and coherence before
any hardware is involved.

    python -m anc.simulate --out data/anc/sim
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from anc import dsp, session
from anc.takes import BAND, FS, TAKES


def _resonant(delay_s: float, f0: float, q: float, gain: float, hp: float | None = None,
              length: int = 4800) -> np.ndarray:
    """Pure delay followed by a 2nd-order resonance (and optional high-pass): a plausible LF path."""
    h = np.zeros(length)
    h[int(round(delay_s * FS))] = gain
    b, a = signal.iirpeak(f0, q, fs=FS)
    h = signal.lfilter(b, a, h) * q + h * 0.3              # resonance on top of a direct part
    if hp:
        h = signal.sosfilt(signal.butter(2, hp, "highpass", fs=FS, output="sos"), h)
    return h


TRUTH = dict(
    roundtrip_samples=350,          # interface out -> in latency (7.29 ms)
    contact_delay_s=0.0002,         # table speaker -> contact mic
    mic_delay_s=0.0025,             # table speaker -> mic (structure + air)
    secondary_delay_s=0.0010,       # stand speaker -> mic
    airborne_contact_gain=0.02,     # stand speaker -> contact mic coupling
    ambient_rel_db=-10.0,           # uncorrelated airborne noise at the mic, rel. primary, in BAND
    contact_snr_db=35.0,            # piezo + preamp noise, rel. the table-take contact signal, in BAND
)


def paths() -> dict[str, np.ndarray]:
    t = TRUTH
    return {
        "table_contact": _resonant(t["contact_delay_s"], 140, 4, 1.0),
        "table_mic": _resonant(t["mic_delay_s"], 90, 3, 0.5, hp=40),
        "stand_mic": _resonant(t["secondary_delay_s"], 110, 2, 0.6, hp=70),
        "stand_contact": _resonant(0.0015, 140, 4, t["airborne_contact_gain"]),
    }


def render(stim: np.ndarray, h_contact: np.ndarray, h_mic: np.ndarray, rng, ambient: float,
           contact_noise: float) -> np.ndarray:
    n = len(stim)
    rt = TRUTH["roundtrip_samples"]
    c = signal.fftconvolve(stim, h_contact)[:n]
    m = signal.fftconvolve(stim, h_mic)[:n]
    amb = dsp.bandpass(rng.standard_normal(n), FS, (BAND[0], 2000.0)) * ambient
    c = c + contact_noise * rng.standard_normal(n)        # piezo + preamp noise (white)
    m = m + amb + 1e-4 * rng.standard_normal(n)
    return np.stack([dsp.delay(c, rt), dsp.delay(m, rt)], 1)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    session.write_stimuli(a.out)
    p = paths()

    # Ambient level: set relative to the primary disturbance in BAND at the mic.
    ref = signal.fftconvolve(session.noise(), p["table_mic"])[:len(session.noise())]
    unit = dsp.bandpass(rng.standard_normal(len(ref)), FS, (BAND[0], 2000.0))
    ambient = np.sqrt(np.mean(dsp.bandpass(ref, FS, BAND) ** 2) / np.mean(dsp.bandpass(unit, FS, BAND) ** 2)) \
        * 10 ** (TRUTH["ambient_rel_db"] / 20)
    # Contact noise: white, set so the table take has contact_snr_db in BAND.
    c_ref = signal.fftconvolve(session.noise(), p["table_contact"])[:len(ref)]
    white_inband = np.mean(dsp.bandpass(rng.standard_normal(len(ref)), FS, BAND) ** 2)
    contact_noise = np.sqrt(np.mean(dsp.bandpass(c_ref, FS, BAND) ** 2) / white_inband) \
        * 10 ** (-TRUTH["contact_snr_db"] / 20)

    for t in TAKES:
        stim = session.stimulus(t)
        if t.position == "loopback":
            y = np.stack([contact_noise * rng.standard_normal(len(stim)),
                          dsp.delay(stim, TRUTH["roundtrip_samples"])], 1)
        elif t.position == "stand":
            y = render(stim, p["stand_contact"], p["stand_mic"], rng, ambient, contact_noise)
        else:                                             # table, or silence (stim = 0)
            y = render(stim, p["table_contact"], p["table_mic"], rng, ambient, contact_noise)
        sf.write(a.out / f"{t.name}.wav", y, FS, subtype="FLOAT")

    meta = {"simulated": True, "fs": FS, "device": "simulation", "notes": "anc/simulate.py"}
    (a.out / "session.json").write_text(json.dumps(meta, indent=2))
    truth = dict(TRUTH, primary_lead_s=TRUTH["mic_delay_s"] - TRUTH["contact_delay_s"])
    (a.out / "truth.json").write_text(json.dumps(truth, indent=2))
    print(f"wrote {len(TAKES)} takes to {a.out}")


if __name__ == "__main__":
    main()
