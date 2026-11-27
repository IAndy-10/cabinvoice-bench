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

Run:

```
.venv-eval/bin/python eval/prepare.py --vb data/voicebank_demand --tcar data/demand/TCAR_48k.zip --out data/bench --n-clips 100
.venv-eval/bin/python eval/bench.py run    --whisper small.en   # resumable; ~1 h on a laptop CPU
.venv-eval/bin/python eval/bench.py report                      # results/bench/{table.md,summary.json,*.png}
```

- `prepare.py` mixes clean clips with TCAR at fixed SNRs (active-speech RMS vs noise RMS) and writes a noise-only reel at the same noise gain.
- `bench.py` runs the real `CabinVoiceBenchCLI` (latency-aligned, same DSP and Silero VAD as the plugin), so numbers are for the shipped code path.
- WER is corpus WER (total errors / total reference words) after Whisper's English text normaliser, with a 95 % clip-level bootstrap CI and a paired bootstrap for the difference to bypass.
- `smoke_cli.py` is the CLI sanity test (lag 0, bypass exactness).
