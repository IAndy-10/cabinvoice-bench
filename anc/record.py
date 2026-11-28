"""Record an Experiment B session through a 2-in/2-out interface (guided, one take at a time).

    python -m anc.record --list-devices
    python -m anc.record --device "Scarlett" --out data/anc/2026-11-29-desk --level-check
    python -m anc.record --device "Scarlett" --out data/anc/2026-11-29-desk

Every take plays on output 1 and records inputs 1 (contact, Hi-Z) and 2 (mic) with the same stream
settings, so the interface round trip is the same in every take (the loopback takes measure it).
Existing takes are kept unless you choose to redo them, so a session can be resumed.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf

from anc import dsp, session
from anc.takes import BAND, FS, TAKES

BLOCKSIZE = 64
LATENCY = "low"                  # smallest stable buffering: the loop latency a host-based controller
                                 # could get. The round trip is measured (loopback), not assumed.


def _sd():
    import sounddevice as sd                              # imported late: tests don't need PortAudio
    return sd


def find_device(name: str) -> int:
    sd = _sd()
    hits = [i for i, d in enumerate(sd.query_devices())
            if name.lower() in d["name"].lower() and d["max_input_channels"] >= 2
            and d["max_output_channels"] >= 1]
    if len(hits) != 1:
        raise SystemExit(f"device '{name}': {len(hits)} matches with ≥2 inputs; use --list-devices")
    return hits[0]


def playrec(stim: np.ndarray, dev: int) -> np.ndarray:
    sd = _sd()
    y = sd.playrec(stim.astype(np.float32)[:, None], samplerate=FS, device=dev,
                   input_mapping=[1, 2], output_mapping=[1], blocksize=BLOCKSIZE,
                   latency=LATENCY, blocking=True)
    return np.asarray(y, dtype=np.float64)


def report(name: str, y: np.ndarray) -> list[str]:
    """Print levels per channel; return warnings."""
    warn = []
    for i, ch in enumerate(["contact (in1)", "mic (in2)"]):
        peak = 20 * np.log10(np.max(np.abs(y[:, i])) + 1e-12)
        inband = 10 * np.log10(np.mean(dsp.bandpass(y[:, i], FS, BAND) ** 2) + 1e-20)
        print(f"    {ch:14s} peak {peak:6.1f} dBFS   {BAND[0]:.0f}-{BAND[1]:.0f} Hz RMS {inband:6.1f} dBFS")
        if peak > -1:
            warn.append(f"{ch} clipped or nearly ({peak:.1f} dBFS): lower the input gain or speaker level")
        if "silence" not in name and "loopback" not in name and peak < -45:
            warn.append(f"{ch} very low ({peak:.1f} dBFS): raise gain or speaker level")
    if "loopback" in name and np.max(np.abs(y[:, 1])) < 10 ** (-40 / 20):
        warn.append("loopback input 2 is nearly silent: is the cable from output 1 to input 2?")
    return warn


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", help="substring of the interface name")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--level-check", action="store_true", help="play 5 s of noise and show levels, then exit")
    a = ap.parse_args(argv)
    sd = _sd()
    if a.list_devices:
        print(sd.query_devices())
        return
    if not (a.device and a.out):
        ap.error("--device and --out are required")
    dev = find_device(a.device)
    info = sd.query_devices(dev)
    sd.check_input_settings(device=dev, channels=2, samplerate=FS)
    sd.check_output_settings(device=dev, channels=1, samplerate=FS)
    print(f"Device: {info['name']} @ {FS} Hz, blocksize {BLOCKSIZE}, latency '{LATENCY}'")
    if int(info["default_samplerate"]) != FS:
        print(f"  ! device is set to {info['default_samplerate']:.0f} Hz. Set it to {FS} Hz in Audio MIDI "
              "Setup: macOS sample-rate conversion adds latency and would inflate the round trip.")

    if a.level_check:
        print("Level check: 5 s of noise on output 1. Aim for mic peaks around -12 dBFS, contact above -40.")
        for w in report("noise", playrec(session.noise()[:5 * FS], dev)):
            print("  !", w)
        return

    a.out.mkdir(parents=True, exist_ok=True)
    session.write_stimuli(a.out)
    meta_p = a.out / "session.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {
        "simulated": False, "fs": FS, "device": info["name"], "blocksize": BLOCKSIZE,
        "latency": LATENCY, "started": datetime.now().isoformat(timespec="seconds"),
        "notes": input("Describe the rig (speaker model, table, mic distances, gains): ").strip(),
        "takes": {}}

    for t in TAKES:
        path = a.out / f"{t.name}.wav"
        if path.exists() and input(f"\n{t.name} exists. Redo? [y/N] ").strip().lower() != "y":
            continue
        while True:
            print(f"\n=== {t.name} ({t.position}) ===\n{t.instructions}")
            if input("Enter to record, 's' to skip: ").strip().lower() == "s":
                break
            stim = session.stimulus(t)
            print(f"  recording {len(stim) / FS:.0f} s ...")
            y = playrec(stim, dev)
            warns = report(t.name, y)
            for w in warns:
                print("  !", w)
            if input("Keep this take? [Y/n] ").strip().lower() != "n":
                sf.write(path, y, FS, subtype="FLOAT")
                meta["takes"][t.name] = {"time": datetime.now().isoformat(timespec="seconds"),
                                         "warnings": warns}
                meta_p.write_text(json.dumps(meta, indent=2))
                break

    print(f"\nDone. Analyse with:\n  .venv-eval/bin/python -m anc.analyze --session {a.out} "
          f"--out results/anc/{a.out.name}")


if __name__ == "__main__":
    main()
