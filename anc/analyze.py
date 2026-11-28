"""Analyse one Experiment B session: latency, paths, coherence ceiling, causality, FxLMS.

    python -m anc.analyze --session data/anc/<name> --out results/anc/<name>

Writes results.json, summary.md and five PNGs to --out.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from anc import dsp, session
from anc.takes import BAND, FS, FS_CTRL, LOOPBACK_REPEATS, SWEEP

# Reference palette (dataviz skill, light mode): categorical slots in fixed order, blue ramp.
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
BLUE_RAMP = ["#9ec5f4", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

IR_S = 0.1                       # impulse-response length kept (s)
CTRL_TAPS = 86                   # controller length at FS_CTRL (43 ms)
FXLMS_MU = 0.02
FXLMS_CYCLES = 5                 # the noise take is looped so FxLMS has time to converge
FXLMS_WIN_S = 5.0
PHASE_ERRORS = [0, 45, 80, 90, 100]


def _style(ax, title, xlabel, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.grid(True, color=GRID, lw=0.8)
    ax.tick_params(colors=INK2)
    for s in ax.spines.values():
        s.set_visible(False)


def _fig(w=7.5, h=4.0):
    fig, ax = plt.subplots(figsize=(w, h), dpi=150, facecolor=SURFACE)
    return fig, ax


def band_rms_db(x: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(dsp.bandpass(x, FS, BAND) ** 2) + 1e-30))


def analyse(sess: Path, out: Path, fxlms_seconds: float | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    sweep = session.sweep()
    f1, f2 = SWEEP["f1"], SWEEP["f2"]
    L = int(IR_S * FS)
    T = {n: session.load_take(sess, n) for n in
         ["T0_silence", "T1_sweep_table", "T2_noise_table", "T3_sweep_stand", "T4_noise_stand"]}
    res: dict = {"session": str(sess), "meta": session.load_meta(sess), "band_hz": BAND}

    # ---- noise floor: in-band level of each input with and without the noise playing
    floor = {ch: band_rms_db(T["T0_silence"][:, i]) for i, ch in enumerate(["contact", "mic"])}
    res["snr_db"] = {
        pos: {ch: band_rms_db(T[take][:, i]) - floor[ch] for i, ch in enumerate(["contact", "mic"])}
        for pos, take in [("table", "T2_noise_table"), ("stand", "T4_noise_stand")]}

    # ---- interface round trip (loopback, repeated)
    rts = []
    for k in range(1, LOOPBACK_REPEATS + 1):
        y = session.load_take(sess, f"T5_loopback_{k}")[:, 1]
        rts.append(dsp.peak_delay(dsp.deconvolve(y, sweep, FS, f1, f2, L)))
    rt = float(np.mean(rts))
    res["roundtrip"] = {"samples": rts, "mean_ms": 1e3 * rt / FS, "spread_samples": float(np.ptp(rts))}

    # ---- impulse responses (all include the round trip; acoustic delay = onset - rt)
    ir = {
        "table→contact": dsp.deconvolve(T["T1_sweep_table"][:, 0], sweep, FS, f1, f2, L),
        "table→mic": dsp.deconvolve(T["T1_sweep_table"][:, 1], sweep, FS, f1, f2, L),
        "stand→mic (S)": dsp.deconvolve(T["T3_sweep_stand"][:, 1], sweep, FS, f1, f2, L),
    }
    res["ir_onset_ms"] = {k: 1e3 * (dsp.onset_delay(h) - rt) / FS for k, h in ir.items()}

    # ---- primary lead time: how long the reference precedes the disturbance
    x48, d48 = T["T2_noise_table"][:, 0], T["T2_noise_table"][:, 1]
    lag, lags, cc = dsp.gcc_phat(x48, d48, FS, BAND, max_lag=0.02)
    res["lead_ms"] = {
        "gcc_phat": 1e3 * lag,
        "ir_onsets": res["ir_onset_ms"]["table→mic"] - res["ir_onset_ms"]["table→contact"],
    }

    # ---- coherence and the feed-forward ceiling
    coh = {pos: dsp.coherence_ceiling(T[take][:, 0], T[take][:, 1], FS, BAND)
           for pos, take in [("table", "T2_noise_table"), ("stand", "T4_noise_stand")]}
    res["coherence"] = {pos: {k: c[k] for k in ("band_ceiling_db", "band_mean_coherence",
                                                 "coherence_bias_floor", "ceiling_at_half_nperseg_db",
                                                 "nperseg")} for pos, c in coh.items()}

    # ---- control rate: secondary path, causal bound vs loop delay, FxLMS
    x, d = session.to_ctrl(x48), session.to_ctrl(d48)
    sw_c = session.to_ctrl(sweep)
    s_meas = dsp.deconvolve(session.to_ctrl(T["T3_sweep_stand"][:, 1]), sw_c, FS_CTRL, f1,
                            0.4 * FS_CTRL, int(IR_S * FS_CTRL))
    rt_c = int(round(rt * FS_CTRL / FS))
    s_ac = s_meas[rt_c:]                                  # acoustic secondary path only
    delays = list(range(0, int(0.030 * FS_CTRL) + 1))
    if rt_c not in delays:
        delays = sorted(delays + [rt_c])
    bound = dsp.causal_wiener_vs_delay(x, d, s_ac, delays, CTRL_TAPS, FS_CTRL, BAND)
    res["causal_bound"] = bound
    res["attenuation_at_roundtrip_db"] = next(b["attenuation_db"] for b in bound if b["delay_samples"] == rt_c)
    res["attenuation_at_zero_delay_db"] = bound[0]["attenuation_db"]

    xl, dl = np.tile(x, FXLMS_CYCLES), np.tile(d, FXLMS_CYCLES)
    if fxlms_seconds is not None:
        xl, dl = xl[:int(fxlms_seconds * FS_CTRL)], dl[:int(fxlms_seconds * FS_CTRL)]
    runs, diverged = {}, {}
    for phi in PHASE_ERRORS:
        r = dsp.fxlms(xl, dl, s_ac, CTRL_TAPS, FXLMS_MU, phase_error_deg=phi)
        runs[f"phi={phi}"] = dsp.running_attenuation_db(dl, r["e"], FS_CTRL, BAND, FXLMS_WIN_S)
        bad = np.flatnonzero(~np.isfinite(r["e"]))
        diverged[f"phi={phi}"] = float(bad[0] / FS_CTRL) if len(bad) else None
    r = dsp.fxlms(xl, dl, s_ac, CTRL_TAPS, FXLMS_MU, loop_delay=rt_c)
    runs["roundtrip"] = dsp.running_attenuation_db(dl, r["e"], FS_CTRL, BAND, FXLMS_WIN_S)

    def final(att):                                       # mean of the last 3 windows
        tail = att[-3:]
        return None if np.any(~np.isfinite(tail)) else float(np.mean(tail))

    res["fxlms"] = {"mu": FXLMS_MU, "taps": CTRL_TAPS, "seconds": len(xl) / FS_CTRL,
                    "final_attenuation_db": {k: final(v[1]) for k, v in runs.items()},
                    "diverged_at_s": diverged}

    _plots(out, ir, rt, coh, lags, cc, lag, bound, rt_c, res, runs)
    (out / "results.json").write_text(json.dumps(res, indent=2))
    (out / "summary.md").write_text(_summary(res))
    return res


def _plots(out, ir, rt, coh, lags, cc, lag, bound, rt_c, res, runs):
    # 1. impulse responses, time axis with the round trip removed
    fig, ax = _fig()
    for (k, h), c in zip(ir.items(), C):
        t = (np.arange(len(h)) - rt) / FS * 1e3
        ax.plot(t, h / np.max(np.abs(h)), color=c, lw=1.4, label=k)
    ax.set_xlim(-2, 20)
    ax.legend(frameon=False, labelcolor=INK2)
    _style(ax, "Measured impulse responses (round trip removed, peak-normalised)", "time (ms)", "amplitude")
    fig.tight_layout(); fig.savefig(out / "irs.png"); plt.close(fig)

    # 2. coherence ceiling, structure-borne vs airborne-only source
    fig, ax = _fig()
    for (pos, cdict), c, lab in zip(coh.items(), C, ["speaker on table (structure-borne)",
                                                     "speaker off table (airborne only)"]):
        f = cdict["f"]
        m = (f >= BAND[0]) & (f <= BAND[1])
        ax.plot(f[m], cdict["ceiling_db"][m], color=c, lw=2,
                label=f"{lab}: {cdict['band_ceiling_db']:.1f} dB in band")
    ax.legend(frameon=False, labelcolor=INK2)
    _style(ax, "Feed-forward ANC ceiling  −10·log10(1 − γ²)", "frequency (Hz)", "max attenuation (dB)")
    fig.tight_layout(); fig.savefig(out / "coherence.png"); plt.close(fig)

    # 3. GCC-PHAT lead time
    fig, ax = _fig(7.5, 3.2)
    ax.plot(lags * 1e3, cc, color=C[0], lw=1.4)
    ax.axvline(lag * 1e3, color=INK2, lw=1, ls="--")
    ax.annotate(f"mic lags contact by {lag * 1e3:.2f} ms", (lag * 1e3, cc.max()), xytext=(8, -4),
                textcoords="offset points", color=INK, fontsize=9, va="top")
    _style(ax, f"GCC-PHAT, contact → mic, {BAND[0]:.0f}–{BAND[1]:.0f} Hz", "lag (ms)", "")
    fig.tight_layout(); fig.savefig(out / "gcc_phat.png"); plt.close(fig)

    # 4. causal bound vs loop delay
    fig, ax = _fig()
    dm = [b["delay_ms"] for b in bound]
    at = [b["attenuation_db"] for b in bound]
    ax.plot(dm, at, color=C[0], lw=2, marker="o", ms=4)
    ax.axhline(res["coherence"]["table"]["band_ceiling_db"], color=INK2, lw=1, ls=":")
    ax.annotate("coherence ceiling (non-causal)", (dm[-1], res["coherence"]["table"]["band_ceiling_db"]),
                xytext=(0, 4), textcoords="offset points", ha="right", color=INK2, fontsize=9)
    rt_ms = 1e3 * rt_c / FS_CTRL
    ax.axvline(rt_ms, color=C[1], lw=1.5)
    ax.annotate(f"this interface's round trip, {res['roundtrip']['mean_ms']:.2f} ms\n"
                f"(grid {rt_ms:.1f} ms) → {res['attenuation_at_roundtrip_db']:.1f} dB",
                (rt_ms, min(at)), xytext=(6, 6), textcoords="offset points", color=INK, fontsize=9)
    _style(ax, f"Best causal {CTRL_TAPS}-tap controller vs added loop delay (out of sample)",
           "loop delay beyond the acoustic secondary path (ms)", "attenuation (dB)")
    fig.tight_layout(); fig.savefig(out / "causal_bound.png"); plt.close(fig)

    # 5. FxLMS convergence with phase error in the secondary-path model
    fig, ax = _fig()
    for phi, c in zip(PHASE_ERRORS, BLUE_RAMP):
        t, a = runs[f"phi={phi}"]
        ax.plot(t, a, color=c, lw=2, label=f"{phi}° error")
    t, a = runs["roundtrip"]
    ax.plot(t, a, color=C[1], lw=2, label="0° error, + interface round trip")
    ax.axhline(0, color=INK2, lw=0.8)
    div = [f"{k[4:]}°: diverged at {v:.1f} s" for k, v in res["fxlms"]["diverged_at_s"].items() if v is not None]
    if div:
        ax.text(0.99, 0.04, "\n".join(div), transform=ax.transAxes, ha="right", va="bottom",
                color=INK, fontsize=9)
    ax.set_ylim(-10, max(5, np.nanmax([np.nanmax(v[1][np.isfinite(v[1])], initial=0) for v in runs.values()]) + 2))
    ax.legend(frameon=False, labelcolor=INK2, fontsize=8, ncol=2)
    _style(ax, "Offline FxLMS on the recorded takes: phase error in Ŝ", "time (s)", f"in-band attenuation, {FXLMS_WIN_S:.0f} s windows (dB)")
    fig.tight_layout(); fig.savefig(out / "fxlms.png"); plt.close(fig)


def _summary(r: dict) -> str:
    fx = r["fxlms"]["final_attenuation_db"]
    fmt = lambda v: "diverged" if v is None else f"{v:.1f} dB"
    lines = [
        f"# Experiment B summary: `{r['session']}`", "",
        f"Band {r['band_hz'][0]:.0f}–{r['band_hz'][1]:.0f} Hz. Simulated: {r['meta'].get('simulated', False)}.", "",
        "| Quantity | Value |", "|---|---|",
        f"| Interface round trip | {r['roundtrip']['mean_ms']:.2f} ms (spread {r['roundtrip']['spread_samples']:.1f} samples over {len(r['roundtrip']['samples'])} takes) |",
        f"| In-band SNR, table take (contact / mic) | {r['snr_db']['table']['contact']:.1f} / {r['snr_db']['table']['mic']:.1f} dB |",
        f"| Lead time, GCC-PHAT | {r['lead_ms']['gcc_phat']:.2f} ms |",
        f"| Lead time, IR onsets | {r['lead_ms']['ir_onsets']:.2f} ms |",
        f"| Secondary path onset (acoustic) | {r['ir_onset_ms']['stand→mic (S)']:.2f} ms |",
    ]
    for pos, lab in [("table", "structure-borne"), ("stand", "airborne only")]:
        c = r["coherence"][pos]
        lines.append(f"| Coherence ceiling, {lab} | {c['band_ceiling_db']:.1f} dB (mean γ² "
                     f"{c['band_mean_coherence']:.2f}; {c['ceiling_at_half_nperseg_db']:.1f} dB at half "
                     f"the segment length) |")
    lines += [
        f"| Causal bound, no added delay | {r['attenuation_at_zero_delay_db']:.1f} dB |",
        f"| Causal bound, + interface round trip | {r['attenuation_at_roundtrip_db']:.1f} dB |",
    ]
    dv = r["fxlms"]["diverged_at_s"]
    lines += [f"| FxLMS final, {k} | {fmt(v)}"
              + (f" (at {dv[k]:.1f} s)" if dv.get(k) is not None else "") + " |" for k, v in fx.items()]
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--session", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fxlms-seconds", type=float, default=None, help="limit FxLMS runs (speed)")
    a = ap.parse_args(argv)
    analyse(a.session, a.out, a.fxlms_seconds)
    print((a.out / "summary.md").read_text())


if __name__ == "__main__":
    main()
