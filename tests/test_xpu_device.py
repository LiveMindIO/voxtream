import json
from unittest.mock import Mock

import pytest
import torch

from voxtream import generator
from voxtream.config import DeviceConfiguration, SpeechGeneratorConfig, XPUDevice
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
        config.device_configuration = DeviceConfiguration(XPUDevice(index))
        generator.SpeechGenerator(config)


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
        config.device_configuration = DeviceConfiguration(XPUDevice(None))
        generator.SpeechGenerator(config)


@pytest.mark.parametrize(
    "selection,supported,expected",
    [(None, False, False), (None, True, True), (XPUDevice(None), False, False),
     (XPUDevice(None, True), False, True), (XPUDevice(None, False), True, False)],
)
def test_xpu_graphs_default_and_override(monkeypatch, config, selection, supported, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(XPUDevice, "_supports_xpu_graphs", lambda self: supported)

    model = Mock(mog_input_proj=None)
    model.config.dep_former_head = "ar"
    model.config.languages = ()
    monkeypatch.setattr(generator, "load_generator_model", lambda **kwargs: (model, {}))
    for name in ("load_mimi_model", "load_speaker_encoder", "ESpeak", "LazySidonSE"):
        monkeypatch.setattr(generator, name, Mock())
    monkeypatch.setattr(generator, "patch_kv_cache_for_cuda_graph", lambda: None)
    config.device_configuration = DeviceConfiguration(selection)
    generator.SpeechGenerator(config)
    assert isinstance(model._temp_former, generator.CUDAGraphed) is expected
