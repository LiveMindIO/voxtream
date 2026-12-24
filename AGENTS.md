# VoXtream inference

Load presets with `SpeechGeneratorConfig.load(path)` and serialize with `to_dict()`.
Keep GPU IDs relative to the process-visible devices. Scope the selected device
to initialization and every generator resume; callers can switch threads or GPUs
between frames. CPU fallback owns thread tuning for PyTorch and GGUF.

See the README for the stable Arc stack. Run `python -m pytest tests/test_devices.py
tests/test_generator_device_configuration.py tests/test_list_languages.py` and
`mypy voxtream`. Install the `asr` extra separately from XPU inference.
