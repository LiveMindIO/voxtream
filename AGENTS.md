# VoXtream inference

GPU indices are relative to PyTorch's visible devices. Scope initialization and
each generator resume, including close. Never change the caller's current GPU.
Use `SpeechGeneratorConfig.load(path)` and `to_dict()` for presets.
Run `python -m pytest tests/test_devices.py tests/test_generator_device_configuration.py
tests/test_xpu_device.py tests/test_list_languages.py` and `mypy voxtream`.

PyTorch 2.15 exports `torch.accelerator.Graph` on CUDA but rejects construction.
Use CUDA's graph API there. Warm up on real steps only: extra calls advance
streaming caches. Keep variable phone rows on XPU for BF16 output parity.
Run `python -m pytest tests/test_graphs.py tests/test_execution_setup.py`.
Create Mimi graphs inside the streaming context and reuse them only while
Moshi resets the same buffers in place. Copy outputs before the next replay.
