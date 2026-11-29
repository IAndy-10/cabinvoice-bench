# CabinVoice Bench

[![CI](https://github.com/IAndy-10/cabinvoice-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/IAndy-10/cabinvoice-bench/actions/workflows/ci.yml)

Real-time, single-microphone speech enhancement front-end for in-car voice assistants, and a measurement harness that follows each front-end choice from the microphone to the recognizer and the turn-taking decision.

```
Mic ─► [ CabinVoice Bench: Bypass | Wiener (strength s) | RNNoise ] ─► ASR (Whisper) ─► transcript
                     │                                   │
               DNSMOS P.835 · PESQ · STOI           WER ± 95% CI
               measured latency · block time        false VAD triggers/min (turn-taking)
```

## The question

> **Which front-end makes a voice assistant hear correctly most often in car noise, and what does it cost in latency and CPU?**

Noise suppression is usually tuned for human listeners. Voice assistants fail on machine decisions: road noise trips the VAD (a false barge-in or wake), and a suppressor that sounds cleaner can remove detail the recognizer needs. Chondhekar et al. (2025) report enhancement raising semantic WER by 1.1 to 46.6 points absolute with MetricGAN+, and vendor tests (Krisp) report suppressed audio roughly doubling Whisper's WER while helping the VAD.

The working hypothesis is that **a voice front-end needs two different "clean" signals**: aggressive suppression for turn-taking, little or none for recognition. CabinVoice Bench measures that trade-off on recorded in-car noise and tests a split-path front-end. It is a reproducible replication and extension of a known effect, not a new discovery.

## Modes

| Mode | Algorithm | Latency (measured) | What it tests |
|------|-----------|--------------------|---------------|
| **Bypass** | None | 0 samples | Baseline |
| **Wiener** | Decision-directed a priori SNR (Ephraim & Malah 1984), α = 0.98, gain floor −26 dB, noise floor updated only when the VAD says silence | 1023 samples = 21.31 ms | Classical DSP |
| **Wiener, strength s** | Same filter; applied gain G^s, s ∈ [0, 1]. The SNR estimator always tracks the full-strength estimate, so only the output changes | 21.31 ms | Suppression-strength curve (WER vs s) |
| **RNNoise** | Hybrid DSP + GRU, 22 bands (Valin 2018), 480-sample frames, 48 kHz only | 959 samples = 19.98 ms | Neural library integration |

Latencies are measured by `Tests/TestLatency.cpp` (cross-correlation, irregular host block sizes) and must equal what each mode reports to the host. RNNoise's 959 samples are the FIFO (479) plus RNNoise's own analysis/synthesis overlap (480).

## Architecture

```
Input (48 kHz; stereo is folded to mono, output copied to all channels)
  │
  ├──► Downsampler (8th-order Butterworth LPF @ 6.4 kHz, fractional decimation)
  │      └─► SPSC ring ──► Worker thread: Silero VAD v5 (ONNX Runtime, 16 kHz, 32 ms chunks)
  │                           └─► atomic probability + speech flag (300 ms hangover)
  │                                 (gates Wiener noise-floor updates)
  │
  ├──► Mode switch
  │      ├─ Bypass:  pass-through
  │      ├─ Wiener:  STFT (1024-pt, sqrt-Hann, 50% overlap) ─► DD-SNR gains ^ s ─► iSTFT/OLA
  │      └─ RNNoise: FIFO (480) ─► rnnoise_process_frame   (pass-through if sr ≠ 48 kHz)
  │
  └──► Output gain ─► metering (RMS, peak via atomics)
```

The VAD is a side-chain: audio never passes through it, and inference never runs on the audio thread.

**Real-time constraints:**
- No heap allocations or locks in `processBlock`, including the block that switches mode (templated callbacks, pre-allocated buffers). Checked by `Tests/TestRealtimeSafety.cpp`, see below
- Lock-free SPSC ring and atomics between the audio and VAD threads
- ONNX inference on a worker thread; exceptions are caught there and disable the VAD instead of terminating the host
- `ScopedNoDenormals`; latency changes are stored in an atomic by the audio thread and applied by a message-thread timer
- RNNoise's lazily allocated FFT tables are built in `prepare()` (one silent frame), not on the first audio frame

**Real-time safety test.** `TestRealtimeSafety` runs the plugin's real `processBlock()` at 48 kHz with irregular host blocks (17 to 1024 samples) and the Silero worker running. It spends 10 s in each mode while strength and input gain change, and counts every operator new/delete, every malloc/free (macOS `malloc_logger`) and every `pthread_mutex_lock` made on the audio thread. Each counter is checked with a canary before the run. Result: **0 heap operations and 0 locks** in Bypass, Wiener and RNNoise, mode-switch blocks included.

The test found two violations in earlier code, both on the mode-switch block: posting the latency change with `AsyncUpdater` took a lock and allocated (1 + 1), and RNNoise allocated its FFT tables on its first frame (3 allocations). It fails on that code and passes on the current code. Limits: it does not see `std::mutex` (implemented in libc++.dylib, so the hook cannot see it), but `Source/` does not use `std::mutex` or any other lock type (`grep -rnE "mutex|lock_guard|CriticalSection|condition_variable" Source` finds nothing); it does not measure timing (deadline misses) and does not cover the editor/GUI thread.

## Build

```bash
brew install onnxruntime          # macOS; elsewhere pass -DONNXRUNTIME_ROOT=<prefix>
cd cabinvoice-bench
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(sysctl -n hw.ncpu)
ctest --test-dir build --output-on-failure

# CLI smoke test (needs numpy, soundfile, scipy): checks length, zero lag and VAD segments in every mode
python3 eval/smoke_cli.py build/CabinVoiceBenchCLI_artefacts/Release/CabinVoiceBenchCLI
```

**Requirements:** CMake 3.22+, a C++17 compiler, ONNX Runtime (tested with 1.32.0 from Homebrew). JUCE 8.0.4 and RNNoise v0.1.1 are fetched automatically.

ONNX Runtime is found locally rather than downloaded: the `microsoft/onnxruntime` GitHub release URLs stopped resolving in Nov 2026.

**Targets:**
- `CabinVoiceBench`: Standalone, VST3, AU
- `CabinVoiceBenchCLI`: offline WAV processor used by the eval harness
- `TestSTFT`, `TestLatency`, `TestSileroVAD`, `TestRealtimeSafety`: run by `ctest`

### VAD model

The Silero VAD v5 model ships in `models/silero_vad.onnx` (MIT). The plugin looks for it, in order: next to the binary, in the bundle's `Resources/`, in `~/Library/Application Support/CabinVoice Bench/`, then in the source tree (dev builds). If it is missing the plugin still runs, shows "VAD off" in the editor, and the Wiener noise floor never updates.

## Offline CLI

```bash
./build/CabinVoiceBenchCLI_artefacts/Release/CabinVoiceBenchCLI \
    --mode wiener --strength 0.5 \
    --input noisy_48k.wav --output out/wiener_s0.5/noisy.wav \
    --vad-events out/wiener_s0.5/noisy.vad.json
```

- **Same DSP as the plugin:** same objects, parameters, block size (default 512) and Silero gating. The VAD flag for a block is the decision of the last 32 ms chunk ending at or before it, i.e. the plugin with zero inference delay.
- **Latency-aligned output:** output sample n corresponds to input sample n, with the same length, in every mode, so PESQ/STOI/segSNR are not biased against the filters.
- **48 kHz input only.** Resample upstream with a zero-phase resampler; the eval harness does this.
- `--vad-events` writes per-chunk probabilities and speech segments for both the input and the processed output. The output track is what a VAD placed after the filter would see (split-path analysis).
- `--no-vad` falls back to treating the first 500 ms as noise (legacy behaviour).
- `--mode whisper-tuned` is kept only for older result files (α = 0.92, floor −20 dB).

## Evaluation

| Layer | Metric |
|-------|--------|
| Recognition | Normalised corpus WER, speaker-cluster bootstrap 95% CI, Bonferroni-adjusted paired deltas (Whisper small.en, temperature 0) |
| Turn-taking | Missed-speech rate vs energy labels on the clean clip; false VAD onsets per minute on a 5-min noise-only reel; threshold sweep |
| End to end | **VAD-gated WER**: the ASR hears only the segments the VAD passed (200 ms pre-roll), so VAD misses become deleted words |
| Audio | DNSMOS P.835 (SIG / BAK / OVRL, checked against Microsoft's `dnsmos_local.py`), PESQ and STOI as legacy proxies |
| Cost | Measured algorithmic latency (tests), block time |

**Conditions (`data/bench2`):**
- Speech: LibriSpeech test-clean, 200 clips, 40 speakers, 2,528 words.
- Noise: recorded in-car noise (DEMAND `TCAR`, channel 1, 100 Hz high-pass), mixed at A-weighted SNR 10 / 0 / −5 dB(A). By ITU-T P.56 active level these are ≈ 9.2 / −0.8 / −5.8 dB(A); see `eval/README.md`.
- Commands to reproduce: `eval/README.md`.

### Results (Whisper small.en, TCAR)

RNNoise numbers were re-measured after the `FIFOAdapter` fix in v1.0.1. In v1.0, that bug zeroed about 4.9% of RNNoise output.

**1. Suppression never helped recognition, and it hurt more as noise got worse.** WER % on the full clip. In brackets: the change against bypass, with its adjusted CI.

| front-end | 10 dB(A) | 0 dB(A) | −5 dB(A) |
|---|---|---|---|
| Bypass | 4.8 | 11.1 | 23.8 |
| Wiener s = 0.5 | 4.8 | 11.7 | 26.1 |
| Wiener s = 1.0 | 6.1 (+1.3 [+0.2, +2.6]) | 16.9 (+5.8 [+3.7, +8.4]) | 31.4 (+7.6 [+4.8, +10.2]) |
| RNNoise | 5.8 (+0.9 [+0.0, +2.1]) | 19.7 (+8.6 [+6.0, +11.6]) | 60.6 (+36.7 [+23.7, +58.5]) |

At −5 dB(A), Whisper got stuck repeating itself on 4 RNNoise clips. Two of them ("do not, do not, …") add 257 wrong words. With errors capped at each clip's length, RNNoise's WER is 50.4%. It is still the worst front-end.

![Full-clip WER against false VAD onsets per minute for each front-end, one panel per SNR](docs/img/two_cleans.png)
*Full-clip WER vs false VAD onsets/min on the noise-only reel (threshold 0.5). No front-end has a lower WER than bypass (Wiener 0.5 ties it at 10 dB(A)); only Wiener 0.5 and 1.0 produced false onsets.*

**2. The VAD needs suppression, but against misses, not false triggers.**
- At the default threshold 0.5, Silero produced no false onsets on 5 min of TCAR, even unprocessed (one onset in 5 min only at threshold 0.05). Full-strength Wiener added 0.6 to 0.8 per minute.
- Without suppression the VAD went deaf. At threshold 0.5 it missed 21% of speech frames at 0 dB(A) and 80% at −5 dB(A). With RNNoise it missed 9% and 32%; with Wiener s = 0.5, 11% and 30%.

![Missed speech frames against false VAD onsets per minute as the Silero threshold sweeps 0.05 to 0.95, one panel per SNR](docs/img/vad_curves.png)
*Silero threshold sweep (0.05–0.95): missed speech frames vs false onsets/min. At the best zero-false-onset threshold, bypass misses 7.1% of speech at 0 dB(A) (best suppressors 5.2%, RNNoise and Wiener 0.25). At −5 dB(A) it misses 58.9% (best 17.5%, Wiener 0.5; RNNoise 19.1%).*

**3. The split path (suppressed signal → VAD, raw signal → ASR) was the best system at 0 and −5 dB(A), and cost nothing at 10 dB(A).** VAD-gated WER %:

| VAD path → ASR path | 10 dB(A) | 0 dB(A) | −5 dB(A) |
|---|---|---|---|
| Bypass → Bypass | 4.6 | 24.8 | 82.6 |
| RNNoise → RNNoise | 6.1 | 20.3 | 57.1 |
| Wiener 1.0 → Wiener 1.0 | 5.9 | 28.4 | 52.0 |
| **RNNoise → Bypass** | **4.8** | **13.0** | **41.3** |
| **Wiener 0.5 → Bypass** | **4.8** | **14.5** | **40.4** |

- At 10 dB(A) the split path costs nothing compared with bypass: +0.2 [−0.4, +0.8].
- It beats the best single-path system by 7.4 points at 0 dB(A) (−7.4 [−9.7, −5.0]) and by 10.6 points at −5 dB(A) (−10.6 [−16.1, −5.7]). Paired deltas, Bonferroni-adjusted.

**4. Perceived quality ranks the front-ends in reverse.** At 0 dB(A), RNNoise has the best DNSMOS (OVRL 1.97, BAK 3.14) and the worst WER (19.7%). Bypass has the worst DNSMOS (OVRL 1.12, BAK 1.20) and the best WER (11.1%).

Full tables: `results/bench2/table.md`, `vad_sweep.md`, `split_path.md` (generated, not committed). Results are specific to this ASR, this VAD and this noise recording.

## Status

| Component | State |
|-----------|-------|
| STFT/OLA engine | Done; reconstruction and latency tests pass |
| Wiener + strength, RNNoise (48 kHz guard, measured latency) | Done; latency test passes |
| Silero VAD v5 (worker thread, anti-aliased downsampler) | Done; model test passes |
| JUCE plugin (Standalone, VST3, AU) | Builds; real-time safety test passes (0 allocations, 0 locks on the audio thread); pluginval 1.0.4 passes on the Release VST3 and AU at strictness 5 and 10 (in-process, macOS; the AU run includes auval, and Steinberg's VST3 validator was not run); Standalone run live with a mic on macOS (2026-11-28): audio passes in all three modes, mode switches don't crash, the VAD meter tracks speech, RNNoise shows inactive at 44.1 kHz |
| `CabinVoiceBenchCLI` (latency-aligned, VAD-gated, VAD events) | Done; smoke test passes |
| Eval harness (WER + cluster CIs, DNSMOS, P.56, VAD sweep, split path) | Done |
| In-car noise experiment on TCAR, split path | Done (one noise, one ASR) |
| Harder noises, second ASR, real-acoustics recording | Planned |
| Experiment B: desk ANC feasibility (`anc/`) | Analysis validated on a simulated testbed (`pytest anc`); desk recording not yet made |

## Project structure

```
cabinvoice-bench/
├── CMakeLists.txt
├── Source/
│   ├── Plugin/        PluginProcessor (mode switch, strength, mono fold, metering), PluginEditor (mode, strength, VAD meter, status)
│   ├── Parameters/    ParameterIDs (mode v2, strength, gains), ParameterLayout
│   ├── DSP/
│   │   ├── STFT/STFTEngine.h          1024-pt STFT/OLA, sqrt-Hann
│   │   ├── Wiener/WienerSuppressor.h  DD-SNR, gain floor, strength
│   │   ├── RNNoise/RNNoiseWrapper.*   RNNoise v0.1.1 + FIFO, 48 kHz only
│   │   ├── VAD/SileroModel.*          synchronous Silero v5 inference + hangover (CLI, tests, worker)
│   │   ├── VAD/SileroVAD.*            real-time wrapper: ring + worker thread
│   │   ├── VAD/Downsampler.h          host rate → 16 kHz, anti-aliased, RT-safe
│   │   └── Common/                    SPSCRingBuffer, FIFOAdapter
│   └── CLI/BlockProcessor.cpp         offline processor
├── Tests/             TestSTFTPerfectReconstruction, TestLatency, TestSileroVAD, TestRealtimeSafety
├── anc/               Experiment B, desk ANC feasibility: guided recording, simulator, analysis, tests; see anc/README.md
├── eval/              benchmark harness (prepare.py, bench.py, metrics.py, vad_sweep.py, split_path.py, check_dnsmos.py), CLI smoke test, download script; see eval/README.md
└── models/            silero_vad.onnx
```

## Limitations

- Single microphone (no beamforming), no acoustic echo cancellation, no calibrated SPL.
- In-car noise comes from one public recording (DEMAND `TCAR`) rather than a vehicle under test. The noise-only reel is cut from the same recording as the mixes.
- Digital mixing of read speech: no Lombard effect (people speak louder and differently in noise), no cabin acoustics.
- One ASR (Whisper small.en, batch) and one VAD (Silero v5). Production in-car ASR is usually streaming and trained on in-domain data.
- VAD ground truth is energy labels on the clean clip, not forced alignment. Thresholds other than 0.5 are replays of the hangover logic on saved probabilities.
- Experiment B (`anc/`) is an offline study on a desk, not a vehicle; see `anc/README.md` for its own limitations.
- `data/bench2` set speech level with an ad-hoc active level (0.83 dB above ITU-T P.56 on average); `prepare.py` now defaults to P.56.

## Key references

- Ephraim, Y. & Malah, D. (1984). "Speech Enhancement Using a Minimum Mean-Square Error Short-Time Spectral Amplitude Estimator." IEEE Trans. ASSP.
- Valin, J.-M. (2018). "A Hybrid DSP/Deep Learning Approach to Real-Time Full-Band Speech Enhancement." IEEE MMSP.
- Iwamoto, K. et al. (2022). "How Bad Are Artifacts?: Analyzing the Impact of Speech Enhancement Errors on ASR." Interspeech.
- Chondhekar, S. et al. (2025). "When De-noising Hurts: A Systematic Study of Speech Enhancement Effects on Modern Medical ASR Systems." arXiv:2512.17562.
- Reddy, C. K. A., Gopal, V. & Cutler, R. (2022). "DNSMOS P.835." ICASSP.
- Valentini-Botinhao, C. et al. (2016). "Speech Enhancement for a Noise-Robust Text-to-Speech Synthesis System." Interspeech.
- Thiemann, J., Ito, N. & Vincent, E. (2013). "The Diverse Environments Multi-channel Acoustic Noise Database (DEMAND)."
- Bastianelli, E. et al. (2020). "SLURP: A Spoken Language Understanding Resource Package." EMNLP.
- ETSI EG 202 396-1: background noise simulation for speech quality testing.
- ITU-T P.56: objective measurement of active speech level.
- Panayotov, V. et al. (2015). "LibriSpeech: An ASR Corpus Based on Public Domain Audio Books." ICASSP.
- Silero VAD: https://github.com/snakers4/silero-vad

## License

Portfolio project by Italo Rojas. Not licensed for commercial use. SLURP audio is CC BY-NC 4.0 and is not redistributed here.
