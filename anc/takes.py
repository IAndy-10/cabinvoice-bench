"""Take list for Experiment B, shared by record.py, simulate.py and analyze.py.

Rig (one speaker, 2-in/2-out interface, one clock):
    in1 = contact (piezo) mic on the table, Hi-Z input   -> reference x (accelerometer stand-in)
    in2 = basic mic at ear height                        -> error / disturbance d
    out1 = the speaker

The speaker plays two roles in turn. On the table it is the structure-borne noise source (primary
path). On a stand off the table, aimed at the mic, it is the anti-noise source (secondary path S).
FxLMS runs offline on the recordings, so the two never need to play at once.
"""
from __future__ import annotations

from dataclasses import dataclass

FS = 48_000
FS_CTRL = 2_000                  # control-rate analysis (decimate by 24; 0.5 ms resolution)
BAND = (30.0, 300.0)             # noise band played and analysed
SWEEP = dict(f1=20.0, f2=20_000.0, duration=10.0)
SWEEP_TAIL = 2.0                 # seconds of silence recorded after the sweep (IR decay)
NOISE_S = 60.0
SILENCE_S = 10.0
LOOPBACK_REPEATS = 3


@dataclass(frozen=True)
class Take:
    name: str
    stimulus: str                # "silence" | "sweep" | "noise"
    position: str                # "table" | "stand" | "loopback" | "any"
    instructions: str


TAKES = [
    Take("T0_silence", "silence", "any",
         "Everything connected, speaker silent. Measures the noise floor of both inputs."),
    Take("T1_sweep_table", "sweep", "table",
         "Speaker ON THE TABLE, firmly coupled (lying on its back or side, cone free). Contact mic "
         "taped flat to the table ~30 cm from the speaker. Mic at ear height above the table."),
    Take("T2_noise_table", "noise", "table",
         "Same positions as T1. Plays 60 s of 30-300 Hz noise."),
    Take("T3_sweep_stand", "sweep", "stand",
         "Move the speaker OFF the table (floor stand, chair or a stack of books on the floor; it "
         "must not touch the table), aimed at the mic from ~30 cm. Do not move the mics."),
    Take("T4_noise_stand", "noise", "stand",
         "Same positions as T3. Airborne-only noise: the contact mic should lose most coherence."),
    *[Take(f"T5_loopback_{i}", "sweep", "loopback",
           "Unplug the mic from input 2 and connect output 1 -> input 2 with a cable (pad the "
           "level: output low, input gain at minimum). Direct monitoring OFF.")
      for i in range(1, LOOPBACK_REPEATS + 1)],
]


def by_name(name: str) -> Take:
    return next(t for t in TAKES if t.name == name)
