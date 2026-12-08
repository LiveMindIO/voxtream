import pytest
import torch

from voxtream.devices import (
    CPUDevice,
    CUDADevice,
    XPUDevice,
    parse_device,
    DeviceConfiguration,
)


@pytest.fixture
def hardware(monkeypatch):
    def configure(cuda, xpu):
        for backend, count in ((torch.cuda, cuda), (torch.xpu, xpu)):
            monkeypatch.setattr(backend, "is_available", lambda n=count: n > 0)
            monkeypatch.setattr(backend, "device_count", lambda n=count: n)

    return configure


@pytest.mark.parametrize(
    "cuda,xpu,expected", [(2, 3, "cuda:0"), (0, 2, "xpu:0"), (0, 0, "cpu")]
)
def test_auto_selects_first_visible_device(hardware, cuda, xpu, expected):
    hardware(cuda, xpu)
    config = DeviceConfiguration()
    assert config.resolve_device() == torch.device(expected)
    assert config.use_hardware_acceleration == (expected != "cpu")


@pytest.mark.parametrize(
    "selection,expected",
    [
        (CUDADevice(1), "cuda:1"),
        (XPUDevice(2), "xpu:2"),
        (parse_device("xpu:2"), "xpu:2"),
        (parse_device("cuda"), "cuda:0"),
        (parse_device("cpu"), "cpu"),
        (parse_device("auto"), "cuda:0"),
    ],
)
def test_explicit_selection(hardware, selection, expected):
    hardware(4, 3)
    config = DeviceConfiguration(selection)
    assert config.resolve_device() == torch.device(expected)
    assert config.use_hardware_acceleration == (expected != "cpu")


@pytest.mark.parametrize(
    "selection", [CUDADevice(None), XPUDevice(-1), XPUDevice(9)]
)
def test_invalid_selection_does_not_fall_back(hardware, selection):
    hardware(0, 1)
    with pytest.raises(ValueError):
        DeviceConfiguration(selection).resolve_device()


@pytest.mark.parametrize("text", ["mps", "cpu:1", "cuda:-1", "xpu:"])
def test_invalid_cli_device(text):
    with pytest.raises(ValueError):
        parse_device(text)


def test_cli_index_does_not_wrap(hardware):
    hardware(1, 1)
    with pytest.raises(ValueError):
        DeviceConfiguration(parse_device("cuda:256")).resolve_device()


@pytest.mark.parametrize("kind", ["cuda", "xpu"])
def test_unspecified_device_id(hardware, kind):
    hardware(2, 3)
    config = DeviceConfiguration(parse_device(kind))
    for options in ({"type": kind}, {"type": kind, "device_id": None}):
        assert DeviceConfiguration.from_dict({"device_selection": options}) == config
    assert config.to_dict()["device_selection"]["device_id"] is None
    assert config.resolve_device() == torch.device(kind, 0)
