from types import SimpleNamespace

import pytest
import torch

from voxtream.config import CPUDevice, DeviceConfiguration, parse_device


@pytest.fixture
def hardware(monkeypatch):
    def install(kind, count):
        accelerator = SimpleNamespace(
            current_accelerator=lambda: torch.device(kind) if kind else None,
            is_available=lambda: count > 0,
            device_count=lambda: count,
        )
        monkeypatch.setattr(torch, "accelerator", accelerator, raising=False)

    return install


@pytest.mark.parametrize("kind", ["cuda", "xpu"])
def test_selection_uses_visible_indices(hardware, kind):
    hardware(kind, 2)
    for request, index in (("auto", 0), (kind, 0), (f"{kind}:1", 1)):
        config = DeviceConfiguration(parse_device(request))
        assert config.resolve_device() == torch.device(kind, index)
        assert config.use_hardware_acceleration
    for index in (2, 256):
        with pytest.raises(ValueError, match="Invalid"):
            DeviceConfiguration(parse_device(f"{kind}:{index}")).resolve_device()


@pytest.mark.parametrize("kind,count", [(None, 0), ("mps", 1), ("cuda", 0), ("xpu", 0)])
def test_only_auto_falls_back(hardware, kind, count):
    hardware(kind, count)
    config = DeviceConfiguration(cpu_fallback=CPUDevice(3))
    assert config.resolve_selection_and_device() == (CPUDevice(3), torch.device("cpu"))
    for request in ("cuda", "xpu"):
        with pytest.raises(ValueError, match=request.upper()):
            DeviceConfiguration(parse_device(request)).resolve_device()


@pytest.mark.parametrize("kind,other", [("cuda", "xpu"), ("xpu", "cuda")])
def test_wrong_build_is_rejected(hardware, kind, other):
    hardware(kind, 2)
    with pytest.raises(ValueError, match=other.upper()):
        DeviceConfiguration(parse_device(other)).resolve_device()
    assert DeviceConfiguration(parse_device("cpu")).resolve_device() == torch.device("cpu")


@pytest.mark.parametrize("text", ["mps", "cpu:1", "cuda:-1", "xpu:"])
def test_invalid_cli_device(text):
    with pytest.raises(ValueError):
        parse_device(text)


def test_cuda_before_accelerator_api(monkeypatch):
    monkeypatch.delattr(torch, "accelerator", raising=False)
    monkeypatch.setattr(torch.backends.cuda, "is_built", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert DeviceConfiguration().resolve_device() == torch.device("cuda:0")
