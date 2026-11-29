#!/usr/bin/env python3
"""CabinVoice Bench harness: front-ends x in-car SNRs -> WER, VAD, DNSMOS.

    python eval/bench.py run    --bench data/bench --results results/bench --whisper small.en
    python eval/bench.py report --bench data/bench --results results/bench

`run` is resumable: every (snr, config, clip) result is a JSON file that is
skipped if it already exists.  Front-ends are the real CLI binary, so the numbers
come from the same DSP + Silero VAD path as the plugin.

Metrics per clip: normalised word errors (Whisper, temperature 0), DNSMOS P.835,
PESQ-wb / STOI (legacy proxies), VAD speech recall against the clean clip.
Per reel (noise only): false VAD onsets per minute on the processed output.
"""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M  # noqa: E402

log = logging.getLogger("bench")
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLI = ROOT / "build/CabinVoiceBenchCLI_artefacts/Release/CabinVoiceBenchCLI"
VAD_MODEL = ROOT / "models/silero_vad.onnx"

# name -> (CLI mode, strength)
CONFIGS: dict[str, tuple[str, float]] = {
    "bypass": ("bypass", 1.0),
    "wiener-0.25": ("wiener", 0.25),
    "wiener-0.5": ("wiener", 0.5),
    "wiener-0.75": ("wiener", 0.75),
    "wiener-1.0": ("wiener", 1.0),
    "rnnoise": ("rnnoise", 1.0),
}


# --------------------------------------------------------------------------
# Front-end (CLI) invocation
# --------------------------------------------------------------------------
def run_cli(cli: Path, config: str, src: Path, dst: Path) -> dict:
    """Run the CLI once; return the VAD-events JSON (cached next to the output)."""
    ev = dst.with_suffix(".json")
    if dst.exists() and ev.exists():
        return json.loads(ev.read_text())
    dst.parent.mkdir(parents=True, exist_ok=True)
    mode, s = CONFIGS[config]
    r = subprocess.run(
        [str(cli), "--mode", mode, "--strength", str(s), "--input", str(src), "--output", str(dst),
         "--vad-model", str(VAD_MODEL), "--vad-events", str(ev)],
        capture_output=True, text=True,
    )
    if r.returncode:
        raise RuntimeError(f"CLI failed for {src.name} [{config}]: {r.stderr.strip()}")
    return json.loads(ev.read_text())


def overlap(a: list[list[float]], b: list[list[float]]) -> float:
    """Total time (s) that interval lists a and b share (each list is sorted, disjoint)."""
    tot, j = 0.0, 0
    for s, e in a:
        while j < len(b) and b[j][1] <= s:
            j += 1
        k = j
        while k < len(b) and b[k][0] < e:
            tot += max(0.0, min(e, b[k][1]) - max(s, b[k][0]))
            k += 1
    return tot


def vad_recall(out_segs: list, clean_segs: list) -> float | None:
    ref = sum(e - s for s, e in clean_segs)
    return None if ref <= 0 else overlap(clean_segs, out_segs) / ref


# --------------------------------------------------------------------------
# Whisper
# --------------------------------------------------------------------------
class Asr:
    def __init__(self, name: str) -> None:
        import whisper

        log.info("loading Whisper %s", name)
        self.model = whisper.load_model(name, device="cpu")

    def __call__(self, audio_16k: np.ndarray) -> str:
        r = self.model.transcribe(audio_16k.astype(np.float32), language="en", temperature=0.0,
                                  condition_on_previous_text=False, fp16=False, verbose=None)
        return r["text"].strip()


def load16(path: Path) -> np.ndarray:
    x, fs = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    return M.resample(x, fs, 16_000)


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------
def cmd_run(a: argparse.Namespace) -> None:
    man = json.loads((a.bench / "manifest.json").read_text())
    clips = man["clips"][: a.n_clips] if a.n_clips else man["clips"]
    snrs = [str(s) for s in (a.snrs or man["snrs"])]
    configs = a.configs or list(CONFIGS)
    cli = Path(a.cli)
    work = a.bench / "out"
    asr = Asr(a.whisper)
    jobs = a.jobs

    # ---- clean reference: ASR ceiling + VAD ground truth ------------------
    ref_events: dict[str, dict] = {}
    with ThreadPoolExecutor(jobs) as ex:
        futs = {c["id"]: ex.submit(run_cli, cli, "bypass", a.bench / "clean" / f"{c['id']}.wav",
                                   work / "clean" / f"{c['id']}.wav") for c in clips}
        for cid, f in futs.items():
            ref_events[cid] = f.result()

    def score(snr: str, config: str, clip: dict, enh: Path, ev: dict) -> None:
        rf = a.results / snr / config / f"{clip['id']}.json"
        if rf.exists():
            return
        deg = load16(enh)
        clean = load16(a.bench / "clean" / f"{clip['id']}.wav")
        hyp = asr(deg)
        errs, nw = M.word_errors(clip["ref"], hyp)
        out = {
            "id": clip["id"], "hyp": hyp, "errs": errs, "words": nw,
            **{f"dnsmos_{k}": v for k, v in M.dnsmos_p835(deg).items()},
            "pesq": M.pesq_wb(clean, deg), "stoi": M.stoi_score(clean, deg),
            "vad_onsets": ev["output"]["num_onsets"],
            "vad_recall": vad_recall(ev["output"]["segments"], ref_events[clip["id"]]["input"]["segments"]),
        }
        rf.parent.mkdir(parents=True, exist_ok=True)
        rf.write_text(json.dumps(out))

    # ---- clean (unprocessed) ceiling --------------------------------------
    for c in ([] if a.skip_clean else clips):
        score("clean", "bypass", c, a.bench / "clean" / f"{c['id']}.wav", ref_events[c["id"]])

    # ---- every SNR x front-end --------------------------------------------
    t0 = time.monotonic()
    for snr in snrs:
        for config in configs:
            with ThreadPoolExecutor(jobs) as ex:
                evs = list(ex.map(lambda c: run_cli(cli, config, a.bench / f"noisy/snr{snr}" / f"{c['id']}.wav",
                                                    work / f"snr{snr}" / config / f"{c['id']}.wav"), clips))
            for c, ev in zip(clips, evs):
                score(snr, config, c, work / f"snr{snr}" / config / f"{c['id']}.wav", ev)
            log.info("snr %s %-12s done (%.0f s elapsed)", snr, config, time.monotonic() - t0)

        # noise-only reel: false VAD onsets/min
        reel_src = a.bench / "reel" / f"snr{snr}.wav"
        dur = man["reel"][snr]["duration_s"]
        reel_json = a.results / f"reel_snr{snr}.json"
        reel = json.loads(reel_json.read_text()) if reel_json.exists() else {}   # merge: keep configs not in this run
        for config in configs:
            ev = run_cli(cli, config, reel_src, work / "reel" / snr / f"{config}.wav")
            reel[config] = {"onsets": ev["output"]["num_onsets"], "minutes": dur / 60,
                            "per_min": ev["output"]["num_onsets"] / (dur / 60)}
        (a.results / f"reel_snr{snr}.json").parent.mkdir(parents=True, exist_ok=True)
        (a.results / f"reel_snr{snr}.json").write_text(json.dumps(reel, indent=1))


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------
def load_cond(res: Path, snr: str, config: str) -> list[dict]:
    d = res / snr / config
    return [json.loads(p.read_text()) for p in sorted(d.glob("*.json"))] if d.is_dir() else []


def cmd_rescore_dnsmos(a: argparse.Namespace) -> None:
    """Recompute DNSMOS in every stored per-clip result from the saved processed audio
    (after the 2026-11-27 fix to match Microsoft's dnsmos_local.py framing/mapping)."""
    man = json.loads((a.bench / "manifest.json").read_text())
    jobs = []
    for snr in ["clean", *map(str, man["snrs"])]:
        for d in sorted((a.results / snr).glob("*")) if (a.results / snr).is_dir() else []:
            for rf in sorted(d.glob("*.json")):
                wav = (a.bench / "clean" / f"{rf.stem}.wav") if snr == "clean" else \
                      (a.bench / "out" / f"snr{snr}" / d.name / f"{rf.stem}.wav")
                jobs.append((rf, wav))
    jobs = jobs[a.shard::a.nshards]                  # run several processes with --shard k --nshards n
    log.info("rescoring DNSMOS for %d results (shard %d/%d)", len(jobs), a.shard, a.nshards)
    for k, (rf, wav) in enumerate(jobs):
        r = json.loads(rf.read_text())
        if r.get("dnsmos_version") == 2:
            continue
        r.update({f"dnsmos_{key}": v for key, v in M.dnsmos_p835(load16(wav)).items()}, dnsmos_version=2)
        rf.write_text(json.dumps(r))
        if k % 500 == 0:
            log.info("%d / %d", k, len(jobs))


def cmd_report(a: argparse.Namespace) -> None:
    man = json.loads((a.bench / "manifest.json").read_text())
    snrs = [str(s) for s in man["snrs"]]
    a.snr_unit = "dB(A)" if man.get("snr_mode") == "aw" else "dB"   # bench2 mixes are A-weighted
    configs = [c for c in CONFIGS if any((a.results / s / c).is_dir() for s in snrs)]
    lines, summary = [], {}
    spk = {c["id"]: c.get("speaker", c["id"].split("_")[0]) for c in man["clips"]}
    n_primary = 6                                   # {wiener-1.0, rnnoise} x 3 SNRs, fixed in advance
    d_level = 1 - 0.05 / n_primary                  # Bonferroni-adjusted CI for the paired deltas

    clean = load_cond(a.results, "clean", "bypass")
    if clean:
        e, w = np.array([r["errs"] for r in clean]), np.array([r["words"] for r in clean])
        g = np.array([spk[r["id"]] for r in clean])
        wer, lo, hi = M.bootstrap_wer(e, w, groups=g)
        lines.append(f"Clean speech, no noise (ASR ceiling): WER {100*wer:.1f}% [{100*lo:.1f}, {100*hi:.1f}], "
                     f"{len(clean)} clips, {len(set(g))} speakers, {int(w.sum())} words. "
                     f"CIs: speaker-cluster bootstrap, 95%; paired deltas {100*d_level:.1f}% "
                     f"(Bonferroni over {n_primary} primary comparisons: wiener-1.0 and rnnoise vs bypass at each SNR).\n")

    # Whisper sometimes loops ("I was so surprised. I was so surprised. ..."): one clip can
    # add 100+ insertions.  Robustness check: WER with each clip's errors capped at its
    # reference length, and the number of clips where errors exceed words + 3.
    rob = ["\n### Hallucination check (errors capped at reference words per clip)\n",
           "| condition | front-end | WER % | capped WER % | looping clips |", "|---|---|---|---|---|"]
    for snr in ["clean", *snrs]:
        for config in configs:
            rs = load_cond(a.results, snr, config)
            if not rs:
                continue
            e = np.array([r["errs"] for r in rs]); w = np.array([r["words"] for r in rs])
            rob.append(f"| {snr} | {config} | {100*e.sum()/w.sum():.1f} | "
                       f"{100*np.minimum(e, w).sum()/w.sum():.1f} | {int(np.sum(e > w + 3))} |")

    for snr in snrs:
        base = {r["id"]: r for r in load_cond(a.results, snr, "bypass")}
        reel = json.loads((a.results / f"reel_snr{snr}.json").read_text()) if (a.results / f"reel_snr{snr}.json").exists() else {}
        lines += [f"### TCAR @ {snr} {a.snr_unit} SNR\n",
                  "| front-end | WER % [95% CI] | ΔWER vs bypass (paired, adj. CI) | false onsets/min | VAD recall | SIG | BAK | OVRL | PESQ | STOI |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for config in configs:
            rs = load_cond(a.results, snr, config)
            if not rs:
                continue
            ids = [r["id"] for r in rs if r["id"] in base]
            e = np.array([r["errs"] for r in rs]); w = np.array([r["words"] for r in rs])
            g = np.array([spk[r["id"]] for r in rs])
            wer, lo, hi = M.bootstrap_wer(e, w, groups=g)
            d = ""
            if config != "bypass" and len(ids) == len(rs):
                eb = np.array([base[r["id"]]["errs"] for r in rs])
                dd, dlo, dhi = M.paired_bootstrap_delta(e, eb, w, groups=g, level=d_level)
                d = f"{100*dd:+.1f} [{100*dlo:+.1f}, {100*dhi:+.1f}]"
            rec = [r["vad_recall"] for r in rs if r["vad_recall"] is not None]
            m = lambda k: np.nanmean([r[k] for r in rs])
            fo = f"{reel[config]['per_min']:.1f}" if config in reel else "—"
            lines.append(f"| {config} | {100*wer:.1f} [{100*lo:.1f}, {100*hi:.1f}] | {d} | {fo} | "
                         f"{100*np.mean(rec):.0f}% | {m('dnsmos_sig'):.2f} | {m('dnsmos_bak'):.2f} | "
                         f"{m('dnsmos_ovrl'):.2f} | {m('pesq'):.2f} | {m('stoi'):.3f} |")
            summary.setdefault(snr, {})[config] = {
                "wer": wer, "ci": [lo, hi], "n_clips": len(rs), "n_words": int(w.sum()),
                "false_onsets_per_min": reel.get(config, {}).get("per_min"),
                "vad_recall": float(np.mean(rec)),
                "dnsmos": {k: float(m(f"dnsmos_{k}")) for k in ("sig", "bak", "ovrl")},
                "pesq": float(m("pesq")), "stoi": float(m("stoi")),
            }
        lines.append("")
    text = "\n".join(lines + rob)
    print(text)
    a.results.mkdir(parents=True, exist_ok=True)
    (a.results / "table.md").write_text(text)
    (a.results / "summary.json").write_text(json.dumps(summary, indent=1))
    if not a.no_plots:
        plots(a, summary, snrs)


# One colour per front-end, same as vad_sweep.py's curves (matplotlib cycle in its plotting order).
FRONTEND_COLORS = {"bypass": "C0", "rnnoise": "C1", "wiener-0.25": "C2", "wiener-0.5": "C3", "wiener-0.75": "C5", "wiener-1.0": "C4"}


def plots(a: argparse.Namespace, summary: dict, snrs: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # WER vs Wiener strength
    fig, ax = plt.subplots(figsize=(6, 4))
    strengths = [(0.0, "bypass"), (0.25, "wiener-0.25"), (0.5, "wiener-0.5"), (0.75, "wiener-0.75"), (1.0, "wiener-1.0")]
    for snr in snrs:
        pts = [(s, summary[snr][c]) for s, c in strengths if c in summary.get(snr, {})]
        if not pts:
            continue
        x = [p[0] for p in pts]
        y = [100 * p[1]["wer"] for p in pts]
        lo = [100 * p[1]["ci"][0] for p in pts]
        hi = [100 * p[1]["ci"][1] for p in pts]
        ax.plot(x, y, marker="o", label=f"{snr} {a.snr_unit}")
        ax.fill_between(x, lo, hi, alpha=0.15)
    ax.set_xlabel("Wiener strength s (0 = bypass)")
    ax.set_ylabel("WER % (normalised, corpus)")
    ax.set_title("WER vs suppression strength, TCAR")
    ax.legend(title="SNR")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(a.results / "wer_vs_strength.png", dpi=150)
    plt.close(fig)

    # two cleans: false triggers/min vs WER
    fig, axs = plt.subplots(1, len(snrs), figsize=(4.2 * len(snrs), 4), squeeze=False)
    for ax, snr in zip(axs[0], snrs):
        for c, v in summary.get(snr, {}).items():
            if v["false_onsets_per_min"] is None:
                continue
            ax.scatter(v["false_onsets_per_min"], 100 * v["wer"], color=FRONTEND_COLORS.get(c))
            ax.annotate(c, (v["false_onsets_per_min"], 100 * v["wer"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.set_title(f"{snr} {a.snr_unit} SNR")
        ax.set_xlabel("false VAD onsets / min (noise only)")
        ax.set_ylabel("WER %")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(a.results / "two_cleans.png", dpi=150)
    plt.close(fig)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("run", cmd_run), ("report", cmd_report), ("rescore-dnsmos", cmd_rescore_dnsmos)):
        p = sub.add_parser(name)
        p.add_argument("--bench", type=Path, default=Path("data/bench"))
        p.add_argument("--results", type=Path, default=Path("results/bench"))
        p.set_defaults(fn=fn)
        if name == "run":
            p.add_argument("--cli", default=str(DEFAULT_CLI))
            p.add_argument("--whisper", default="small.en")
            p.add_argument("--configs", nargs="*", choices=list(CONFIGS))
            p.add_argument("--snrs", nargs="*", type=int)
            p.add_argument("--n-clips", type=int, default=0)
            p.add_argument("--jobs", type=int, default=4)
            p.add_argument("--skip-clean", action="store_true", help="skip the unprocessed-clean ASR ceiling")
        elif name == "rescore-dnsmos":
            p.add_argument("--shard", type=int, default=0)
            p.add_argument("--nshards", type=int, default=1)
        else:
            p.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
