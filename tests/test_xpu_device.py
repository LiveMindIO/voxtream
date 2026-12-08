import json

import pytest
import torch

from voxtream import generator
from voxtream.config import SpeechGeneratorConfig
from voxtream.devices import DeviceConfiguration, XPUDevice
from voxtream.resources import find_file

pytestmark = pytest.mark.skipif(
    not torch.xpu.is_available(), reason="requires a visible Intel XPU"
)


@pytest.fixture
def config():
    return SpeechGeneratorConfig(
        **json.loads(find_file("configs/generator.json").read_text())
    )


@pytest.mark.parametrize("index", [-1, 2])
def test_missing_xpu_is_rejected_before_model_loading(monkeypatch, index, config):
    monkeypatch.setattr(torch.xpu, "device_count", lambda: 2)
    with pytest.raises(ValueError):
        generator.SpeechGenerator(
            config, device_configuration=DeviceConfiguration(XPUDevice(index))
        )


def test_xpu_takes_precedence_over_cuda_and_cpu_gguf(monkeypatch, config):
    monkeypatch.setattr(torch.xpu, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    class ReachedModelLoader(Exception):
        pass

    def load(**kwargs):
        assert kwargs["device"] == "xpu:0"
        assert kwargs["dtype"] == torch.bfloat16
        assert kwargs["gguf"] is None
        raise ReachedModelLoader

    monkeypatch.setattr(generator, "load_generator_model", load)
    with pytest.raises(ReachedModelLoader):
        generator.SpeechGenerator(
            config, device_configuration=DeviceConfiguration(XPUDevice())
        )


@pytest.mark.parametrize("selection", [None, XPUDevice()])
@pytest.mark.parametrize(
    "options,expected", [({}, True), ({"xpu_graphs": False}, False)]
)
def test_xpu_graphs_default_and_override(
    monkeypatch, config, selection, options, expected
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def initialize(self, config, spk_rate_config, compile, selected, xpu_graphs):
        assert selected == torch.device("xpu:0")
        assert xpu_graphs is expected

    monkeypatch.setattr(generator.SpeechGenerator, "_initialize_on_device", initialize)
    generator.SpeechGenerator(
        config, device_configuration=DeviceConfiguration(selection), **options
    )
