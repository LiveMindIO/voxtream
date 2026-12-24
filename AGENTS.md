# VoXtream inference

GPU indices are relative to PyTorch's visible devices. Scope initialization and
each generator resume, including close. Never change the caller's current GPU.
Use `SpeechGeneratorConfig.load(path)` and `to_dict()` for presets.
Run `python -m pytest tests/test_devices.py tests/test_generator_device_configuration.py
tests/test_xpu_device.py tests/test_list_languages.py` and `mypy voxtream`.
