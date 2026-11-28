#!/usr/bin/env python3
"""Build the in-car test set: clean speech + DEMAND TCAR noise at fixed SNRs.

For each selected clean clip (fixed seed) and each SNR, a random TCAR excerpt is
scaled so that  active speech level / noise RMS = SNR  and added to the clean clip.
Default: both A-weighted, speech level by ITU-T P.56 method B.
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


def p56_active_level(x: np.ndarray, sr: int = SR) -> tuple[float, float]:
    """ITU-T P.56 method B active speech level.  Returns (active RMS, activity factor).

    Envelope: two cascaded one-pole smoothers of |x| (time constant 30 ms); a sample
    is active for threshold c_j if the envelope reached c_j within the last 200 ms
    (hangover).  A_j = energy / active samples; the level is where A_j (dB) sits
    the 15.9 dB margin above the threshold C_j (dB), interpolated between the
    thresholds that bracket it.  Thresholds: powers of 2 over 2^-20 .. 2^0 (float audio).
    """
    from scipy.signal import lfilter

    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    g = np.exp(-1.0 / (sr * 0.03))
    p = lfilter([1 - g], [1, -g], np.abs(x))
    q = lfilter([1 - g], [1, -g], p)
    hang = int(round(0.2 * sr))
    idx = np.arange(n)
    energy = float(np.sum(x**2))
    if energy <= 0:
        return 0.0, 0.0
    c_db, a_db = [], []
    for j in range(-20, 1):
        c = 2.0**j
        last = np.maximum.accumulate(np.where(q >= c, idx, -hang - 1))
        act = int(np.sum(idx - last < hang))
        if act == 0:
            break
        c_db.append(20 * np.log10(c))
        a_db.append(10 * np.log10(energy / act))
    d = np.array(a_db) - np.array(c_db) - 15.9           # decreases as the threshold rises
    k = int(np.argmax(d <= 0)) if np.any(d <= 0) else len(d) - 1
    if k == 0 or d[k] > 0:                               # margin never crossed: take the nearest threshold
        lvl_db = a_db[k]
    else:
        f = d[k - 1] / (d[k - 1] - d[k])
        lvl_db = a_db[k - 1] + f * (a_db[k] - a_db[k - 1])
    lvl = 10 ** (lvl_db / 20)
    return float(lvl), float(energy / (n * lvl**2))


def a_weight(x: np.ndarray, sr: int = SR) -> np.ndarray:
    """IEC 61672 A-weighting (bilinear transform of the analogue prototype)."""
    from scipy.signal import bilinear_zpk, sosfilt, zpk2sos

    f1, f2, f3, f4 = 20.598997, 107.65265, 737.86223, 12194.217
    z = [0.0] * 4
    p = [-2 * np.pi * f1] * 2 + [-2 * np.pi * f4] * 2 + [-2 * np.pi * f2, -2 * np.pi * f3]
    k = (2 * np.pi * f4) ** 2
    zd, pd, kd = bilinear_zpk(z, p, k, sr)
    sos = zpk2sos(zd, pd, kd)
    # normalise to 0 dB at 1 kHz
    w = 2 * np.pi * 1000 / sr
    h = np.prod([np.polyval(r[:3], np.exp(1j * w)) / np.polyval(r[3:], np.exp(1j * w)) for r in sos])
    return (sosfilt(sos, x) / abs(h)).astype(np.float32)


def libri_clips(root: Path, per_speaker: int, seed: int, min_s: float, max_s: float):
    """Pick `per_speaker` utterances (min_s..max_s) from each LibriSpeech test-clean speaker."""
    rng = random.Random(seed)
    out = []
    for spk in sorted(p.name for p in root.iterdir() if p.is_dir()):
        utts = []
        for tr in sorted((root / spk).glob("*/*.trans.txt")):
            for line in tr.read_text().splitlines():
                uid, text = line.split(" ", 1)
                f = tr.parent / f"{uid}.flac"
                dur = sf.info(f).duration
                if min_s <= dur <= max_s:
                    utts.append((uid, spk, text, f))
        rng.shuffle(utts)
        out += utts[:per_speaker]
    return out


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
    ap.add_argument("--vb", type=Path, help="VoiceBank+DEMAND dir (clean_testset_wav, testset_txt)")
    ap.add_argument("--libri", type=Path, help="LibriSpeech test-clean dir (overrides --vb); 16 kHz audio is "
                                               "zero-phase upsampled to 48 kHz (band-limited to 8 kHz)")
    ap.add_argument("--per-speaker", type=int, default=4, help="utterances per speaker (LibriSpeech)")
    ap.add_argument("--max-sec", type=float, default=8.0)
    ap.add_argument("--noise-hpf", type=float, default=100.0,
                    help="Hz; high-pass applied to the noise before mixing (mic/electronics roll-off; 0 = off)")
    ap.add_argument("--tcar", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/bench"))
    ap.add_argument("--n-clips", type=int, default=100)
    ap.add_argument("--snrs", type=int, nargs="+", default=[15, 5, 0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--snr-mode", choices=["aw", "broadband"], default="aw",
                    help="aw: A-weighted active-speech vs A-weighted noise (default); broadband: plain RMS "
                         "(meaningless for low-frequency car noise; kept for comparison)")
    ap.add_argument("--speech-level", choices=["p56", "adhoc"], default="p56",
                    help="p56: ITU-T P.56 method B active level (default); adhoc: RMS of 20 ms frames within "
                         "30 dB of the loudest (used for data/bench2, see eval/README.md for the offset)")
    ap.add_argument("--min-sec", type=float, default=1.5)
    args = ap.parse_args()

    def vb_iter():
        clean_dir, txt_dir = args.vb / "clean_testset_wav", args.vb / "testset_txt"
        ids = sorted(p.stem for p in clean_dir.glob("*.wav") if (txt_dir / f"{p.stem}.txt").exists())
        random.Random(args.seed).shuffle(ids)
        for cid in ids:
            x, fs = sf.read(clean_dir / f"{cid}.wav", dtype="float32")
            assert fs == SR and x.ndim == 1, f"{cid}: expected mono 48 kHz"
            yield cid, cid.split("_")[0], (txt_dir / f"{cid}.txt").read_text().strip(), x

    def libri_iter():
        from scipy.signal import resample_poly
        for uid, spk, text, f in libri_clips(args.libri, args.per_speaker, args.seed, args.min_sec, args.max_sec):
            x, fs = sf.read(f, dtype="float32")
            assert fs == 16_000
            yield uid, spk, text, resample_poly(x, 3, 1).astype(np.float32)   # zero-phase 16k -> 48k

    if not (args.vb or args.libri):
        raise SystemExit("give --vb or --libri")
    clip_iter = libri_iter() if args.libri else vb_iter()

    def sp_level(x):
        y = a_weight(x) if args.snr_mode == "aw" else x
        return p56_active_level(y)[0] if args.speech_level == "p56" else active_rms(y)

    def nz_level(x):
        return float(np.sqrt(np.mean((a_weight(x) if args.snr_mode == "aw" else x) ** 2)) + 1e-12)

    noise = load_tcar(args.tcar)
    if args.noise_hpf > 0:
        from scipy.signal import butter, sosfilt
        noise = sosfilt(butter(4, args.noise_hpf, "hp", fs=SR, output="sos"), noise).astype(np.float32)
    print(f"TCAR: {len(noise) / SR:.1f} s, rms {np.sqrt(np.mean(noise**2)):.4f}")
    rng = np.random.default_rng(args.seed)

    for sub in ("clean", "reel", *[f"noisy/snr{s}" for s in args.snrs]):
        (args.out / sub).mkdir(parents=True, exist_ok=True)

    manifest = {"seed": args.seed, "snrs": args.snrs, "noise": "DEMAND TCAR ch01 48k", "snr_mode": args.snr_mode,
                "noise_hpf_hz": args.noise_hpf, "speech_level": args.speech_level,
                "corpus": "librispeech-test-clean" if args.libri else "voicebank-test", "clips": [], "reel": {}}
    speech_levels = []
    for cid, speaker, ref, x in clip_iter:
        if len(manifest["clips"]) >= args.n_clips:
            break
        if len(x) < args.min_sec * SR:
            continue
        s_rms = sp_level(x)
        speech_levels.append(s_rms)
        offset = int(rng.integers(0, len(noise)))
        nz = noise_excerpt(noise, len(x), offset)
        n_rms = nz_level(nz)

        entry = {"id": cid, "speaker": speaker, "ref": ref, "offset": offset, "speech_rms": s_rms, "mixes": {}}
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
    med_scale = float(np.median([c['scale'] for c in manifest['clips']]))
    n_rms = nz_level(noise)
    for snr in args.snrs:
        g = ref_speech / (n_rms * 10 ** (snr / 20))
        reel = noise * g
        reel *= med_scale                       # same level scaling as the speech clips
        reel *= min(1.0, PEAK / float(np.max(np.abs(reel))))
        sf.write(args.out / "reel" / f"snr{snr}.wav", reel, SR, subtype="PCM_24")
        manifest["reel"][str(snr)] = {"noise_gain": g, "duration_s": len(reel) / SR}

    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"{len(manifest['clips'])} clips x {len(args.snrs)} SNRs -> {args.out}")


if __name__ == "__main__":
    main()
