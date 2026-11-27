#!/usr/bin/env python3
"""Build the in-car test set: clean speech + DEMAND TCAR noise at fixed SNRs.

For each selected clean clip (fixed seed) and each SNR, a random TCAR excerpt is
scaled so that  active-speech RMS / noise RMS = SNR  and added to the clean clip.
A noise-only reel (no speech at all) is written per SNR at the *same noise gain*
a speech clip would get, so false VAD onsets per minute are measured at the
noise level the front-end actually faces.

    python eval/prepare.py --vb data/voicebank_demand --tcar data/demand/TCAR_48k.zip \
        --out data/bench --n-clips 100 --snrs 15 5 0

Outputs (under --out):
    clean/<id>.wav          scaled clean reference (48 kHz, 24-bit)
    noisy/snr<N>/<id>.wav   mixture
    reel/snr<N>.wav         noise-only reel
    manifest.json           clip ids, reference text, gains, offsets, seed
"""
from __future__ import annotations

import argparse
import io
import json
import random
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 48_000
PEAK = 0.95


def active_rms(x: np.ndarray, sr: int = SR, win_ms: float = 20.0, range_db: float = 30.0) -> float:
    """RMS over frames within `range_db` of the loudest frame (speech-active level)."""
    n = int(sr * win_ms / 1000)
    m = len(x) // n
    if m == 0:
        return float(np.sqrt(np.mean(x**2)) + 1e-12)
    frames = x[: m * n].reshape(m, n)
    e = np.mean(frames**2, axis=1)
    keep = e >= e.max() * 10 ** (-range_db / 10)
    return float(np.sqrt(np.mean(e[keep])) + 1e-12)


def load_tcar(path: Path) -> np.ndarray:
    """Load DEMAND TCAR (zip of channel wavs, or a single wav) as mono 48 kHz."""
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            wavs = sorted(n for n in z.namelist() if n.lower().endswith(".wav") and "__MACOSX" not in n)
            if not wavs:
                raise SystemExit(f"no wav in {path}")
            # DEMAND TCAR is a 16-channel array; ch01 is used for every mix (single-mic setup).
            x, fs = sf.read(io.BytesIO(z.read(wavs[0])), dtype="float32")
        assert fs == SR, f"TCAR must be 48 kHz, got {fs}"
        return x if x.ndim == 1 else x[:, 0]
    x, fs = sf.read(path, dtype="float32")
    assert fs == SR
    return x if x.ndim == 1 else x[:, 0]


def noise_excerpt(noise: np.ndarray, n: int, offset: int) -> np.ndarray:
    idx = (offset + np.arange(n)) % len(noise)
    return noise[idx]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vb", type=Path, required=True, help="VoiceBank+DEMAND dir (clean_testset_wav, testset_txt)")
    ap.add_argument("--tcar", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/bench"))
    ap.add_argument("--n-clips", type=int, default=100)
    ap.add_argument("--snrs", type=int, nargs="+", default=[15, 5, 0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-sec", type=float, default=1.5)
    args = ap.parse_args()

    clean_dir = args.vb / "clean_testset_wav"
    txt_dir = args.vb / "testset_txt"
    ids = sorted(p.stem for p in clean_dir.glob("*.wav") if (txt_dir / f"{p.stem}.txt").exists())
    random.Random(args.seed).shuffle(ids)

    noise = load_tcar(args.tcar)
    print(f"TCAR: {len(noise) / SR:.1f} s, rms {np.sqrt(np.mean(noise**2)):.4f}")
    rng = np.random.default_rng(args.seed)

    for sub in ("clean", "reel", *[f"noisy/snr{s}" for s in args.snrs]):
        (args.out / sub).mkdir(parents=True, exist_ok=True)

    manifest = {"seed": args.seed, "snrs": args.snrs, "noise": "DEMAND TCAR ch01 48k", "clips": [], "reel": {}}
    speech_levels = []
    for cid in ids:
        if len(manifest["clips"]) >= args.n_clips:
            break
        x, fs = sf.read(clean_dir / f"{cid}.wav", dtype="float32")
        assert fs == SR and x.ndim == 1, f"{cid}: expected mono 48 kHz"
        if len(x) < args.min_sec * SR:
            continue
        ref = (txt_dir / f"{cid}.txt").read_text().strip()
        s_rms = active_rms(x)
        speech_levels.append(s_rms)
        offset = int(rng.integers(0, len(noise)))
        nz = noise_excerpt(noise, len(x), offset)
        n_rms = float(np.sqrt(np.mean(nz**2)) + 1e-12)

        entry = {"id": cid, "ref": ref, "offset": offset, "speech_rms": s_rms, "mixes": {}}
        peaks = []
        mixes = {}
        for snr in args.snrs:
            g = s_rms / (n_rms * 10 ** (snr / 20))
            mixes[snr] = x + g * nz
            peaks.append(float(np.max(np.abs(mixes[snr]))))
            entry["mixes"][str(snr)] = {"noise_gain": g}
        scale = min(1.0, PEAK / max(peaks))  # one gain for the clip so clean/noisy stay level-matched
        entry["scale"] = scale
        sf.write(args.out / "clean" / f"{cid}.wav", x * scale, SR, subtype="PCM_24")
        for snr in args.snrs:
            sf.write(args.out / f"noisy/snr{snr}" / f"{cid}.wav", mixes[snr] * scale, SR, subtype="PCM_24")
        manifest["clips"].append(entry)

    # Noise-only reel: whole TCAR at the mean noise gain used for speech clips.
    ref_speech = float(np.mean(speech_levels))
    n_rms = float(np.sqrt(np.mean(noise**2)) + 1e-12)
    for snr in args.snrs:
        g = ref_speech / (n_rms * 10 ** (snr / 20))
        reel = noise * g
        reel *= min(1.0, PEAK / float(np.max(np.abs(reel))))
        sf.write(args.out / "reel" / f"snr{snr}.wav", reel, SR, subtype="PCM_24")
        manifest["reel"][str(snr)] = {"noise_gain": g, "duration_s": len(reel) / SR}

    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"{len(manifest['clips'])} clips x {len(args.snrs)} SNRs -> {args.out}")


if __name__ == "__main__":
    main()
