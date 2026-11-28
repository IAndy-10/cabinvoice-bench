#!/usr/bin/env python3
"""VAD operating curves: false triggers/min (noise-only reel) vs missed speech.

Works offline from the per-chunk Silero probabilities the CLI already saved
(`<out>/.../*.json`, track "output"), so no model is re-run.  For each threshold
the hangover state machine of `SileroModel::Hangover` is replayed (300 ms, 32 ms
chunks), so thresholds other than the shipped 0.5 are what-if operating points.

Ground truth: 32 ms frames of the *clean* clip whose RMS is within `--label-db`
of the loudest frame (energy labels, independent of any VAD).  Miss rate = share
of labelled-speech frames the VAD output flagged as non-speech.  False onsets
are counted on the noise-only reel (rising edges of the speech flag).

    python eval/vad_sweep.py --bench data/bench2 --results results/bench2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

CHUNK_MS = 32
HANGOVER_MS = 300
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.05), 2)


def flags(prob: np.ndarray, thr: float, hang_ms: int = HANGOVER_MS) -> np.ndarray:
    """Replay SileroModel::Hangover over a probability sequence."""
    out = np.zeros(len(prob), dtype=bool)
    speech, remaining = False, 0
    for i, p in enumerate(prob):
        if p >= thr:
            speech, remaining = True, hang_ms
        elif remaining > 0:
            remaining -= CHUNK_MS
            if remaining <= 0:
                speech = False
        else:
            speech = False
        out[i] = speech
    return out


def onsets(f: np.ndarray) -> int:
    return int(np.sum(f & ~np.concatenate([[False], f[:-1]])))


def energy_labels(path: Path, n: int, label_db: float) -> np.ndarray:
    x, fs = sf.read(path, dtype="float32")
    hop = int(fs * CHUNK_MS / 1000)
    m = min(len(x) // hop, n)
    e = np.mean(x[: m * hop].reshape(m, hop) ** 2, axis=1) + 1e-12
    lab = np.zeros(n, dtype=bool)
    lab[:m] = e >= e.max() * 10 ** (-label_db / 10)
    return lab


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", type=Path, default=Path("data/bench2"))
    ap.add_argument("--results", type=Path, default=Path("results/bench2"))
    ap.add_argument("--label-db", type=float, default=35.0)
    ap.add_argument("--plots", action=argparse.BooleanOptionalAction, default=True)
    a = ap.parse_args()

    man = json.loads((a.bench / "manifest.json").read_text())
    snrs = [str(s) for s in man["snrs"]]
    out = a.bench / "out"
    configs = sorted({p.name for s in snrs for p in (out / f"snr{s}").glob("*") if p.is_dir()})
    clips = man["clips"]
    labels = {}
    summary: dict = {}
    for snr in snrs:
        for cfg in configs:
            reel_json = out / "reel" / snr / f"{cfg}.json"
            if not reel_json.exists():
                continue
            rprob = np.array(json.loads(reel_json.read_text())["output"]["prob"])
            reel_min = len(rprob) * CHUNK_MS / 60000
            probs = []
            for c in clips:
                ej = out / f"snr{snr}" / cfg / f"{c['id']}.json"
                if not ej.exists():
                    break
                pr = np.array(json.loads(ej.read_text())["output"]["prob"])
                if c["id"] not in labels or len(labels[c["id"]]) != len(pr):
                    labels[c["id"]] = energy_labels(a.bench / "clean" / f"{c['id']}.wav", len(pr), a.label_db)
                probs.append((pr, labels[c["id"]]))
            else:
                curve = []
                for t in THRESHOLDS:
                    fo = onsets(flags(rprob, t)) / reel_min
                    miss = np.mean(np.concatenate([~flags(pr, t)[lab] for pr, lab in probs if lab.any()]))
                    curve.append({"thr": float(t), "false_onsets_per_min": float(fo), "miss_rate": float(miss)})
                summary.setdefault(snr, {})[cfg] = curve
    a.results.mkdir(parents=True, exist_ok=True)
    (a.results / "vad_sweep.json").write_text(json.dumps(summary, indent=1))

    # text summary: miss rate at the shipped threshold and at <= 1 false onset/min
    lines = ["| SNR dB(A) | front-end | miss @ thr 0.5 | false onsets/min @ 0.5 | best miss at ≤1 false/min (thr) |", "|---|---|---|---|---|"]
    for snr, d in summary.items():
        for cfg, curve in d.items():
            at5 = next(p for p in curve if abs(p["thr"] - 0.5) < 1e-6)
            ok = [p for p in curve if p["false_onsets_per_min"] <= 1.0]
            best = min(ok, key=lambda p: p["miss_rate"]) if ok else None
            lines.append(f"| {snr} | {cfg} | {100*at5['miss_rate']:.0f}% | {at5['false_onsets_per_min']:.2f} | "
                         + (f"{100*best['miss_rate']:.0f}% ({best['thr']})" if best else "n/a") + " |")
    text = "\n".join(lines)
    print(text)
    (a.results / "vad_sweep.md").write_text(text)

    if a.plots and summary:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axs = plt.subplots(1, len(summary), figsize=(4.4 * len(summary), 4), squeeze=False)
        for ax, (snr, d) in zip(axs[0], summary.items()):
            for cfg, curve in d.items():
                ax.plot([p["false_onsets_per_min"] for p in curve], [100 * p["miss_rate"] for p in curve], marker=".", label=cfg)
            ax.set_xscale("symlog", linthresh=0.2)
            ax.set_title(f"{snr} dB(A) SNR")
            ax.set_xlabel("false VAD onsets / min (noise only)")
            ax.set_ylabel("missed speech frames %")
            ax.grid(alpha=0.3)
        axs[0][0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(a.results / "vad_curves.png", dpi=150)


if __name__ == "__main__":
    main()
