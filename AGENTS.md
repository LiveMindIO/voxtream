# VoXtream XPU fork

Load presets with `SpeechGeneratorConfig.load(path)`. `device_selection` takes
a `type`-tagged object or null for auto. Keep thread counts on `CPUDevice`;
`cpu_fallback` preserves CPU tuning without forcing CPU inference.
`config.to_dict()` writes the current preset format.

The `xpu-voxtream3` branch targets the upstream 0.3.0 generator and LiveMindIO's
`moshi` fork at `692d059`. Use Python 3.12, a PyTorch 2.15 stable or 2.16 nightly XPU wheel,
TorchAudio 2.11 XPU and TorchCodec 0.17 CPU. Install the Moshi fork and this
checkout together. The `asr` extra installs Whisper for evaluation; keep it
out of the XPU inference environment because it pulls generic Triton.

Use `./scripts/benchmark-arc.sh both --device-id 0 --graphs false` to install
and benchmark both versions against the same Moshi revision. For a manual
nightly install, clone the fork alongside this checkout:

```bash
uv venv --python 3.12 .venv
git clone -b xpu-torch216-nightly https://github.com/LiveMindIO/moshi.git ../moshi
git -C ../moshi checkout 692d059
uv pip install . ../moshi/moshi \
  'torch==2.16.0.dev20261130+xpu' 'torchaudio==2.11.0+xpu' 'torchcodec==0.17.0+cpu' \
  --index https://download.pytorch.org/whl/nightly/xpu \
  --index https://download.pytorch.org/whl/xpu --index https://download.pytorch.org/whl/cpu \
  --index https://pypi.org/simple --index-strategy unsafe-best-match
uv pip check
source .venv/bin/activate
```

Run `voxtream --device xpu -t "Hello from Arc" -o trial.wav` to exercise the
default VoXtream3 checkpoint. `--xpu-graphs auto` reads Unified Runtime's
graph record-and-replay flag by platform and device UUID; `false` forces eager
inference and `true` forces graph replay.
The VoXtream2 acoustic codebook loop does not apply to the VoXtream3 MoG head.
Upstream copies the latent buffers and constructs a fresh token frame before
the next replay.
