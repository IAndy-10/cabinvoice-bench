#!/usr/bin/env python3
"""Split-path front-end: the VAD of one path decides what audio the ASR of another path hears.

A voice assistant does not send the whole microphone stream to the recogniser: the
VAD/endpointer cuts out the speech segments and only those are transcribed.  So a
VAD miss is a recognition error (deleted words), and the front-end that feeds the
VAD matters for WER even if the ASR never sees its audio.

For each (vad_path -> asr_path) pair and each clip:
  1. take the speech segments the Silero VAD found on vad_path's *output* track
     (already saved by the CLI in <bench>/out/snr<N>/<vad_path>/<id>.json),
  2. cut those segments, widened by --pre-roll (endpointers keep a short pre-roll
     buffer), out of asr_path's processed audio and concatenate them,
  3. transcribe with Whisper (same model and settings as bench.py).
No segments -> empty transcript (every reference word is a deletion).

Single-path systems are the diagonal (bypass->bypass, rnnoise->rnnoise); the
split path is e.g. rnnoise->bypass: suppressed signal for the VAD, raw for the ASR.

    python eval/split_path.py run    --bench data/bench2 --results results/bench2 --snrs 0
    python eval/split_path.py report --bench data/bench2 --results results/bench2
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M  # noqa: E402
from bench import Asr  # noqa: E402

log = logging.getLogger("split")
SR_ASR = 16_000

# (vad path, asr path); the first three are single-path systems (diagonal)
PAIRS = [
    ("bypass", "bypass"),
    ("rnnoise", "rnnoise"),
    ("wiener-1.0", "wiener-1.0"),
    ("rnnoise", "bypass"),
    ("wiener-0.5", "bypass"),
]


def pair_name(v: str, a: str) -> str:
    return f"vad={v}__asr={a}"


def gate(audio: np.ndarray, sr: int, segs: list[list[float]], pre_roll: float) -> np.ndarray:
    """Concatenate the VAD segments (widened by pre_roll at the start) of audio."""
    parts, last_end = [], 0
    for s, e in segs:
        i0 = max(int((s - pre_roll) * sr), last_end)   # no overlap between widened segments
        i1 = min(int(e * sr), len(audio))
        if i1 > i0:
            parts.append(audio[i0:i1])
            last_end = i1
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


def cmd_run(a: argparse.Namespace) -> None:
    man = json.loads((a.bench / "manifest.json").read_text())
    clips = man["clips"][: a.n_clips] if a.n_clips else man["clips"]
    snrs = [str(s) for s in (a.snrs or man["snrs"])]
    asr = Asr(a.whisper)
    out = a.bench / "out"
    for snr in snrs:
        for v, s in PAIRS:
            d = a.results / "split" / snr / pair_name(v, s)
            d.mkdir(parents=True, exist_ok=True)
            for c in clips:
                rf = d / f"{c['id']}.json"
                if rf.exists():
                    continue
                segs = json.loads((out / f"snr{snr}" / v / f"{c['id']}.json").read_text())["output"]["segments"]
                x, fs = sf.read(out / f"snr{snr}" / s / f"{c['id']}.wav", dtype="float32")
                g = M.resample(gate(x if x.ndim == 1 else x.mean(1), fs, segs, a.pre_roll), fs, SR_ASR)
                hyp = asr(g) if len(g) >= SR_ASR // 10 else ""       # < 100 ms: nothing to transcribe
                errs, nw = M.word_errors(c["ref"], hyp)
                rf.write_text(json.dumps({"id": c["id"], "hyp": hyp, "errs": errs, "words": nw,
                                          "kept_s": len(g) / SR_ASR, "n_segs": len(segs)}))
            log.info("snr %s %-36s done", snr, pair_name(v, s))


def cmd_report(a: argparse.Namespace) -> None:
    man = json.loads((a.bench / "manifest.json").read_text())
    spk = {c["id"]: c["speaker"] for c in man["clips"]}
    root = a.results / "split"
    n_primary = 2 * len(man["snrs"])                # split rnnoise->bypass vs each single path at each SNR
    lvl = 1 - 0.05 / n_primary
    reels = {s: json.loads((a.results / f"reel_snr{s}.json").read_text()) for s in map(str, man["snrs"])
             if (a.results / f"reel_snr{s}.json").exists()}
    lines = ["VAD-gated WER: the ASR hears only what the VAD passed (pre-roll "
             f"{a.pre_roll*1000:.0f} ms). False onsets/min are those of the VAD path on the noise-only reel. "
             f"Speaker-cluster bootstrap, 95% CI; paired deltas at {100*lvl:.1f}% (Bonferroni, {n_primary} comparisons).\n"]
    summary: dict = {}
    for snr in map(str, man["snrs"]):
        if not (root / snr).is_dir():
            continue
        res = {}
        for v, s in PAIRS:
            d = root / snr / pair_name(v, s)
            rs = {json.loads(p.read_text())["id"]: json.loads(p.read_text()) for p in d.glob("*.json")}
            if len(rs) == len(man["clips"]):
                res[(v, s)] = rs
        if not res:
            continue
        ids = sorted(next(iter(res.values())))
        g = np.array([spk[i] for i in ids])
        w = np.array([res[next(iter(res))][i]["words"] for i in ids])
        lines += [f"### TCAR @ {snr} dB(A)\n",
                  "| VAD path → ASR path | gated WER % [95% CI] | Δ split (rnnoise→bypass) minus this | capped WER % (loops) | VAD false onsets/min | clips with no segment |",
                  "|---|---|---|---|---|---|"]
        split = res.get(("rnnoise", "bypass"))
        for (v, s), rs in res.items():
            e = np.array([rs[i]["errs"] for i in ids])
            wer, lo, hi = M.bootstrap_wer(e, w, groups=g)
            dtxt = ""
            if split is not None and (v, s) != ("rnnoise", "bypass"):
                es = np.array([split[i]["errs"] for i in ids])
                dd, dlo, dhi = M.paired_bootstrap_delta(es, e, w, groups=g, level=lvl)
                dtxt = f"{100*dd:+.1f} [{100*dlo:+.1f}, {100*dhi:+.1f}]"
            fo = reels.get(snr, {}).get(v, {}).get("per_min")
            none = sum(1 for i in ids if rs[i]["n_segs"] == 0)
            capped = 100 * np.minimum(e, w).sum() / w.sum()      # Whisper loop check, as in bench.py
            loops = int(np.sum(e > w + 3))
            lines.append(f"| {v} → {s} | {100*wer:.1f} [{100*lo:.1f}, {100*hi:.1f}] | {dtxt} | {capped:.1f} ({loops}) | "
                         f"{'—' if fo is None else f'{fo:.1f}'} | {none} |")
            summary.setdefault(snr, {})[pair_name(v, s)] = {"wer": wer, "ci": [lo, hi], "false_onsets_per_min": fo,
                                                           "clips_no_segment": none}
        lines.append("")
    text = "\n".join(lines)
    print(text)
    (a.results / "split_path.md").write_text(text)
    (a.results / "split_path.json").write_text(json.dumps(summary, indent=1))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("run", cmd_run), ("report", cmd_report)):
        p = sub.add_parser(name)
        p.add_argument("--bench", type=Path, default=Path("data/bench2"))
        p.add_argument("--results", type=Path, default=Path("results/bench2"))
        p.add_argument("--pre-roll", type=float, default=0.2, help="seconds kept before each VAD onset")
        p.set_defaults(fn=fn)
        if name == "run":
            p.add_argument("--whisper", default="small.en")
            p.add_argument("--snrs", nargs="*", type=int)
            p.add_argument("--n-clips", type=int, default=0)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
