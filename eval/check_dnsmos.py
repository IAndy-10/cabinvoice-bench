#!/usr/bin/env python3
"""Check metrics.dnsmos_p835 against Microsoft's reference procedure.

`reference()` is the SIG/BAK/OVRL part of ComputeScore.__call__ in
microsoft/DNS-Challenge DNSMOS/dnsmos_local.py (fetched 2026-11-27), copied line
for line minus the P.808 model and librosa resampling: both functions get the
same 16 kHz array, so any difference is in our framing / mapping.

    python eval/check_dnsmos.py data/bench2/out/snr0/rnnoise/*.wav --limit 20
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M  # noqa: E402

SAMPLING_RATE, INPUT_LENGTH = 16000, 9.01


def reference(audio: np.ndarray) -> tuple[float, float, float]:
    sess = M._dnsmos_session()
    fs = SAMPLING_RATE
    len_samples = int(INPUT_LENGTH * fs)
    while len(audio) < len_samples:
        audio = np.append(audio, audio)
    num_hops = int(np.floor(len(audio) / fs) - INPUT_LENGTH) + 1
    sig, bak, ovr = [], [], []
    for idx in range(num_hops):
        seg = audio[int(idx * fs): int((idx + INPUT_LENGTH) * fs)]
        if len(seg) < len_samples:
            continue
        s, b, o = sess.run(None, {"input_1": np.array(seg).astype("float32")[np.newaxis, :]})[0][0]
        sig.append(M._P_SIG(s)), bak.append(M._P_BAK(b)), ovr.append(M._P_OVR(o))
    return float(np.mean(sig)), float(np.mean(bak)), float(np.mean(ovr))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("wavs", nargs="+", type=Path)
    ap.add_argument("--limit", type=int, default=20)
    a = ap.parse_args()
    worst = 0.0
    for p in a.wavs[: a.limit]:
        x, fs = sf.read(p, dtype="float32")
        x = M.resample(x if x.ndim == 1 else x.mean(1), fs, SAMPLING_RATE)
        ours = M.dnsmos_p835(x)
        ref = reference(x.astype(np.float64))
        d = max(abs(ours[k] - r) for k, r in zip(("sig", "bak", "ovrl"), ref))
        worst = max(worst, d)
        print(f"{p.name:28s} ours {ours['sig']:.3f}/{ours['bak']:.3f}/{ours['ovrl']:.3f}  "
              f"ref {ref[0]:.3f}/{ref[1]:.3f}/{ref[2]:.3f}  max|Δ| {d:.2e}")
    print(f"worst |Δ| over {min(len(a.wavs), a.limit)} clips: {worst:.2e}")
    sys.exit(0 if worst < 1e-3 else 1)


if __name__ == "__main__":
    main()
