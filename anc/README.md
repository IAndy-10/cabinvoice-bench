# Experiment B: desk ANC feasibility

The question: **how much low-frequency, structure-borne noise could a feed-forward ANC system remove,
and what does loop latency cost?** In a car, road noise enters through the body, and accelerometers on
the suspension or body give the controller a head start on the sound that reaches the ear. This is a
desk-scale version of that setup:

| Car | Desk testbed |
|---|---|
| Road/tyre excitation of the body | Speaker lying on the table, playing 30–300 Hz noise |
| Accelerometer on the body (reference) | Contact (piezo) mic taped to the table |
| Error mic near the headrest | Basic mic at ear height |
| Cabin speaker playing anti-noise (secondary path) | The same speaker, moved off the table and aimed at the mic |

Everything is **offline**: the paths and signals are recorded, then the controller is computed and
simulated on the recordings. Nothing here claims real-time cancellation through a USB interface.

## What the analysis reports

1. **Interface round trip** (loopback): the loop latency a controller running on this computer and
   interface would add.
2. **Lead time**: how long the contact mic hears the vibration before the error mic hears the sound
   (GCC-PHAT, and impulse-response onsets).
3. **Coherence ceiling** −10·log10(1 − γ²): the most any linear feed-forward controller using this
   reference can remove, frequency by frequency and over the band. It is measured twice: speaker on
   the table (structure-borne) and off it (airborne only). The second shows why the reference sensor
   must see the same excitation as the ear.
4. **Causal bound vs loop delay**: the best causal FIR controller (fitted on the first half of the
   take, scored on the second) as the loop delay grows. It shows how quickly attenuation is lost once
   latency exceeds the lead time, with this interface's round trip marked.
5. **FxLMS**: the standard adaptive algorithm run on the recorded signals, with 0–100° of phase error
   injected into the secondary-path model. It converges below 90° and diverges at or above it.

## Hardware

- A 2-in/2-out USB interface running at **48 kHz** (set it in Audio MIDI Setup), direct monitoring OFF.
- **in1**: contact (piezo) mic on the **Hi-Z / instrument** input.
- **in2**: the basic mic (enable phantom power only if it is a condenser that needs it).
- **out1**: the speaker (one speaker is enough).
- One short cable for the loopback takes (output 1 → input 2; a TRS/TS jack cable for a Scarlett).
- Tape for the contact mic, something to stand the speaker on that does not touch the table
  (floor stand, chair, stack of books on the floor), a tape measure.

On macOS the terminal needs microphone permission (System Settings → Privacy & Security → Microphone).

## Setup

```
          mic (in2) at ear height, ~40 cm above the table
              |
              |
  ============[table]==========================
     [speaker]        [contact mic (in1)]
      (on its          taped flat,
      back/side)       ~30 cm from speaker
```

1. **Speaker on the table.** Lay it on its back or side so the cabinet sits firmly on the table and the
   cone is not blocked. The table must be shaken by the cabinet; that is the structure-borne path.
2. **Contact mic.** Tape it flat to the table, about 30 cm from the speaker, cable taped down so it
   does not rattle. Do not move it for the rest of the session.
3. **Mic.** Fix it at ear height (stand or a stack of books on the floor beside the table), ~40 cm
   above the table and not touching it. Do not move it for the rest of the session.
4. Write down the distances (speaker → contact, speaker → mic, mic height). The recorder asks for a
   one-line rig description.
5. **Quiet room.** Turn off fans and HVAC if you can. Anything the mic hears that the contact mic does
   not lowers the coherence (that is the measurement, but keep it the noise you mean to measure).

### Levels (do this first)

```
.venv-eval/bin/python -m anc.record --device "Scarlett" --out data/anc/<date>-desk --level-check
```

This plays 5 s of the 30–300 Hz noise and prints peak and in-band levels per input.

- Mic peak around **−12 dBFS**, never above −1 dBFS (the script warns when it clips).
- Contact mic as high as the Hi-Z gain allows without clipping; above −40 dBFS peak is workable.
- Raise the **speaker amp** volume, not the file level. Small speakers move a lot at low
  frequencies: if you hear rattling, buzzing or the cone bottoming out, turn down. Distortion makes
  the mic hear energy the contact mic does not, which corrupts the coherence.
- After this, **do not touch the gains or the speaker volume** for the rest of the session.

## Recording

```
.venv-eval/bin/python -m anc.record --device "Scarlett" --out data/anc/<date>-desk
```

The script walks through the takes one at a time, prints instructions, plays the stimulus, shows
levels, and asks whether to keep each take. Existing takes are kept on a rerun, so you can stop and
resume. About 15 minutes in total.

| Take | Speaker position | Plays | Purpose |
|---|---|---|---|
| T0_silence | anywhere, silent | 10 s silence | Noise floor of both inputs |
| T1_sweep_table | **on the table** | 10 s sweep 20 Hz–20 kHz | Speaker → contact and speaker → mic responses |
| T2_noise_table | on the table | 60 s noise 30–300 Hz | Coherence (structure-borne), lead time, FxLMS data |
| T3_sweep_stand | **off the table**, aimed at the mic from ~30 cm | sweep | Secondary path S |
| T4_noise_stand | off the table | 60 s noise | Coherence, airborne only |
| T5_loopback_1..3 | — (cable out1 → in2, mic unplugged) | sweep ×3 | Interface round trip and its repeatability |

For the loopback takes, turn the speaker/headphone output down, set input 2 to minimum gain and turn
phantom power off before plugging in the cable.

**Check after recording:** the three loopback round trips should agree to within a sample (the summary
prints the spread). If they don't, the stream timing is not repeatable and the lead-time-vs-latency
comparison is not valid; rerun them.

## Analysis

```
.venv-eval/bin/python -m anc.analyze --session data/anc/<date>-desk --out results/anc/<date>-desk
```

It runs in about 30 s and writes `summary.md`, `results.json` and `irs.png`, `coherence.png`,
`gcc_phat.png`, `causal_bound.png` and `fxlms.png`. `data/` and `results/` are git-ignored.

## Validate without hardware

```
.venv-eval/bin/python -m anc.simulate --out data/anc/sim
.venv-eval/bin/python -m anc.analyze --session data/anc/sim --out results/anc/sim
.venv-eval/bin/python -m pytest anc
```

`simulate.py` writes a session with known paths and delays: round trip 350 samples, lead 2.3 ms,
secondary path 1.0 ms, ambient noise 10 dB below the primary at the mic. The tests check that the
analysis recovers them.

| Quantity | Truth | Recovered (sim, seed 0) |
|---|---|---|
| Round trip | 7.29 ms | 7.29 ms |
| Lead time | 2.30 ms | 2.15 (GCC-PHAT) / 2.29 ms (IR onsets) |
| Secondary path onset | 1.00 ms | 0.94 ms |
| Coherence ceiling, structure-borne | ≈ 10 dB | 10.0 dB |
| Causal bound, no added delay | ≤ ceiling | 10.1 dB |
| FxLMS, 0° phase error (300 s) | → causal bound | 9.9 dB |
| FxLMS, 90° / 100° | diverges | diverged at 21.1 / 8.5 s |

### What validation caught

Each of these gave a plausible-looking number on the simulator before it was fixed, and would have
done the same on real data:

| Symptom | Cause | Fix |
|---|---|---|
| Causal bound (10.5 dB) above the non-causal coherence ceiling (8.5 dB), which is impossible | Welch segments (8192 samples) shorter than the ringing of the table resonance bias coherence low | 32768-sample segments; ceiling repeated at half length as a convergence check |
| FxLMS stuck at 5.5 dB against a 10 dB bound, whatever the step size | FxLMS was scored broadband, the bound in-band; uncancellable out-of-band mic noise set the floor | Every attenuation is an in-band (30–300 Hz) power ratio |
| FxLMS at ~3 dB after 20 s; larger steps diverged | A 30–300 Hz reference at 6 kHz is heavily oversampled, so LMS converges very slowly | Control at 2 kHz, 60 s take looped 5× |
| Round trip of 98 ms through a virtual loopback device | PortAudio `latency='high'` adds deep buffers (35–42 ms at `'low'` on the same device) | Recorder uses blocksize 64, `'low'`, and stores both settings |

The FxLMS phase-error limit also depends on the step size: at μ = 0.1 an 80° error already diverged,
while at μ = 0.02 it converged (6.5 dB). The 90° boundary is the small-step limit.

## Method notes

- **Impulse responses.** Exponential sine sweep (Farina) with regularised spectral division and a
  linear-length FFT, so harmonic-distortion products fall at negative time and are discarded. All
  measured responses include the interface round trip; acoustic delays are reported with it removed.
- **Coherence resolution.** The contact → mic path rings at table resonances. Welch segments shorter
  than that ringing bias the coherence low: on the simulator the band ceiling was 3.5 / 8.5 / 10.0 dB
  for segments of 2048 / 8192 / 32768 samples. The default is 32768 (0.68 s, ~175 averages over 60 s),
  and the report repeats the figure at half the segment length as a convergence check (they should
  agree within ~0.5 dB).
- **Comparable numbers.** The ceiling, the causal bound and the FxLMS attenuation are all in-band
  (30–300 Hz) power ratios. Out-of-band noise at the mic cannot be cancelled by any controller and
  would otherwise set a floor unrelated to the controller.
- **Control rate.** Control is analysed at 2 kHz (decimated by 24). A 30–300 Hz reference sampled at
  6 kHz is so oversampled that LMS barely converges in a 60 s take. The decimation filter is
  zero-phase but flat well beyond 300 Hz, so it gives no look-ahead on the content being cancelled.
  Delays are on a 0.5 ms grid.
- **FxLMS data.** The 60 s noise take is looped 5 times (300 s) so the slow modes converge. Step size
  is normalised by the filtered-reference power (μ = 0.02, 86 taps = 43 ms).
- **Phase error.** Ŝ is the measured S with every frequency shifted by a constant angle (Hilbert
  rotation), which is the condition in the textbook FxLMS stability result.

## Limitations

- A desk is not a car body. Absolute numbers describe this table, speaker and room. The method is what
  transfers.
- One reference sensor and one error mic. Production road-noise ANC uses several accelerometers
  (multiple coherence) and several mics and speakers.
- The primary and secondary paths are measured at different times with the same speaker. That is valid
  offline for a time-invariant rig, but the speaker cannot be on the table and on the stand at once,
  so nothing here runs live.
- The interface round trip is that of a general-purpose USB interface and host driver. Dedicated ANC
  hardware has sub-millisecond loops; read its expected attenuation off the causal-bound curve.
- No calibrated SPL. The levels are digital (dBFS).
