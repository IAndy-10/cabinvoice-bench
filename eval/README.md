# Eval harness

Python 3.12 environment (the repo's `.venv` is only for the C++ smoke test):

```
uv venv --python 3.12 .venv-eval && uv pip install --python .venv-eval/bin/python -r eval/requirements.txt
```

One-time data (not committed; `data/` is git-ignored):

```
bash eval/download_voicebank_demand.sh data/voicebank_demand            # clean speech + transcripts
curl -L -o data/demand/TCAR_48k.zip https://zenodo.org/records/1227121/files/TCAR_48k.zip   # DEMAND in-car noise
mkdir -p models/dnsmos && curl -L -o models/dnsmos/sig_bak_ovr.onnx \
  https://raw.githubusercontent.com/microsoft/DNS-Challenge/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx
```

Run (current benchmark, `bench2`):

```
curl -L https://www.openslr.org/resources/12/test-clean.tar.gz | tar xz -C data/librispeech   # LibriSpeech test-clean
.venv-eval/bin/python eval/prepare.py --libri data/librispeech/LibriSpeech/test-clean --per-speaker 5 --n-clips 200 \
    --tcar data/demand/TCAR_48k.zip --out data/bench2 --snrs 10 0 -5
for s in 10 0 -5; do .venv-eval/bin/python eval/bench.py run --bench data/bench2 --results results/bench2 --snrs $s \
    --configs bypass wiener-0.25 wiener-0.5 wiener-1.0 rnnoise & done; wait          # resumable; ~2.5 h on a laptop CPU
# On an 8 GB laptop, run the SNRs one at a time (drop the `&`), with --jobs 3 and OMP_NUM_THREADS=4.
# Three parallel Whisper processes restarted a MacBook during the RNNoise re-run.
.venv-eval/bin/python eval/bench.py report  --bench data/bench2 --results results/bench2   # table.md, summary.json, plots
.venv-eval/bin/python eval/vad_sweep.py     --bench data/bench2 --results results/bench2   # VAD operating curves
for s in 10 0 -5; do .venv-eval/bin/python eval/split_path.py run --bench data/bench2 --results results/bench2 --snrs $s & done; wait
.venv-eval/bin/python eval/split_path.py report --bench data/bench2 --results results/bench2   # VAD-gated WER
```

(Pass `--skip-clean` to the 0 and −5 runs so only one process scores the clean ceiling.)

What each step does:

- **`prepare.py`** mixes clean clips with TCAR (channel 1, 100 Hz high-pass) at fixed SNRs and writes a 5-min noise-only reel per SNR at the same noise gain.
  - SNR is **A-weighted speech level vs A-weighted noise RMS**. Broadband RMS SNR is meaningless for car noise: TCAR has 99.9 % of its power below 200 Hz.
  - Speech level is **ITU-T P.56 method B** (`--speech-level p56`, the default since 2026-11-27).
  - `data/bench2` was built with the earlier ad-hoc level (`adhoc`: RMS of 20 ms frames within 30 dB of the loudest). On its 200 clips, P.56 is 0.83 dB lower (SD 0.33, range −1.94 to −0.18 dB; `results/bench2/p56_offset.json`). Its nominal 10 / 0 / −5 dB(A) are therefore ≈ 9.2 / −0.8 / −5.8 dB(A) by P.56.
- **`bench.py run`** runs the real `CabinVoiceBenchCLI` (latency-aligned, same DSP and Silero VAD as the plugin), so numbers are for the shipped code path.
- **WER** is corpus WER (total errors / total reference words) after Whisper's English text normaliser.
  - CIs: **speaker-cluster bootstrap** (95 %).
  - Paired deltas vs bypass use a Bonferroni-adjusted CI over the 6 pre-declared primary comparisons (wiener-1.0 and rnnoise at each SNR).
  - The report also prints a hallucination check: WER with each clip's errors capped at its reference length, and the number of looping clips.
- **`bench.py rescore-dnsmos`** recomputes DNSMOS in stored results from the saved audio. It was used after the 2026-11-27 DNSMOS fix.
- **`vad_sweep.py`** replays the VAD hangover over the saved per-chunk Silero probabilities at thresholds 0.05–0.95.
  - Ground truth: energy labels on the clean clip (32 ms frames within 35 dB of the loudest).
  - Output: false onsets/min on the noise-only reel vs missed-speech rate.
- **`split_path.py`** measures **VAD-gated WER**: the VAD segments of one front-end (plus 200 ms pre-roll) cut the audio of another, and only those segments go to Whisper, so VAD misses become deleted words. Pairs: three single paths (bypass, rnnoise, wiener-1.0) and two split paths (rnnoise → bypass, wiener-0.5 → bypass).
- **`check_dnsmos.py`** checks `metrics.dnsmos_p835` against the SIG/BAK/OVRL procedure of Microsoft's `dnsmos_local.py`, copied line for line. They differ only in the resampler, and on identical 16 kHz input they match exactly.
- **`smoke_cli.py`** is the CLI sanity test (lag 0, bypass exactness).

Older set: `data/bench` (VoiceBank, 100 clips, 2 speakers, broadband SNR 15 / 5 / 0) is superseded; it did not stress ASR or VAD.
