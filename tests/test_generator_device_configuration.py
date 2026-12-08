import json
import sys

import pytest

from voxtream import run
from voxtream.config import SpeechGeneratorConfig
from voxtream.devices import CPUDevice, DeviceConfiguration, XPUDevice
from voxtream.resources import find_file


@pytest.fixture
def preset():
    return json.loads(find_file("configs/generator.json").read_text())


def test_legacy_threads_leave_selection_automatic(tmp_path, preset):
    del preset["device_configuration"]
    preset["cpu_threads"] = 3
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(preset))
    with pytest.warns(DeprecationWarning, match="device_configuration.cpu_threads"):
        config = SpeechGeneratorConfig.load(path)
    assert config.device_configuration.device_selection is None
    assert config.effective_cpu_threads == 3
    migrated = config.to_dict()
    assert "cpu_threads" not in migrated
    assert SpeechGeneratorConfig(
        **migrated
    ).device_configuration == DeviceConfiguration(cpu_threads=3)


def test_nested_thread_count_wins(preset):
    preset["cpu_threads"] = 8
    with pytest.warns(DeprecationWarning):
        config = SpeechGeneratorConfig(**preset)
    assert config.effective_cpu_threads == 4


@pytest.mark.parametrize(
    "options",
    [
        {"cpu_threads": 0},
        {"cpu_threads": True},
        {"device_selection": "bad"},
        {"device_selection": "cpu", "xpu_graphs": True},
        {"device_selection": "xpu", "xpu_graphs": "false"},
    ],
)
def test_invalid_device_settings_fail_at_load(preset, options):
    preset["device_configuration"] = options
    with pytest.raises(ValueError):
        SpeechGeneratorConfig(**preset)


@pytest.mark.parametrize("device", ["auto", "cpu", "cuda:1", "xpu:2"])
def test_json_round_trip(preset, device):
    options = {"device_selection": device, "cpu_threads": 3}
    if device == "xpu:2":
        options["xpu_graphs"] = False
    preset["device_configuration"] = options
    config = SpeechGeneratorConfig(**preset)
    assert SpeechGeneratorConfig(**json.loads(json.dumps(config.to_dict()))) == config


@pytest.mark.parametrize(
    "args,expected",
    [
        ([], XPUDevice(1, xpu_graphs=False)),
        (["--device", "auto"], None),
        (["--device", "cpu"], CPUDevice()),
    ],
)
def test_cli_device_override(tmp_path, preset, monkeypatch, args, expected):
    preset["device_configuration"] = {
        "device_selection": "xpu:1",
        "xpu_graphs": False,
        "cpu_threads": 2,
    }
    path = tmp_path / "generator.json"
    path.write_text(json.dumps(preset))
    monkeypatch.setattr(sys, "argv", ["voxtream", "--config", str(path), *args])
    monkeypatch.setattr(run, "set_seed", lambda: None)

    class ReachedGenerator(Exception):
        pass

    def capture(config, spk_rate_config):
        assert config.device_configuration == DeviceConfiguration(
            expected, cpu_threads=2
        )
        raise ReachedGenerator

    monkeypatch.setattr(run, "SpeechGenerator", capture)
    with pytest.raises(ReachedGenerator):
        run.main()
