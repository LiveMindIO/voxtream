import pytest
import torch

from voxtream.config import DeviceConfiguration, SpeechGeneratorConfig, XPUDevice
from voxtream.generator import SpeechGenerator
from voxtream.resources import find_file

pytestmark = pytest.mark.skipif(
    not hasattr(torch, "xpu") or not torch.xpu.is_available(),
    reason="requires a visible Intel XPU",
)


def test_stream_restores_callers_device_at_yield_and_close():
    index = torch.xpu.device_count() - 1
    events = []

    class Probe(SpeechGenerator):
        def _initialize_on_device(self, *args):
            events.append(torch.xpu.current_device())

        def generate_stream(self):
            try:
                yield torch.xpu.current_device()
                yield torch.xpu.current_device()
            finally:
                events.append(torch.xpu.current_device())

    config = SpeechGeneratorConfig.load(find_file("configs/generator.json"))
    config.device_configuration = DeviceConfiguration(XPUDevice(index))
    with torch.xpu.device(0):
        stream = Probe(config).generate_stream()
        assert torch.xpu.current_device() == 0
        for _ in range(2):
            assert next(stream) == index
            assert torch.xpu.current_device() == 0
        stream.close()
        assert torch.xpu.current_device() == 0
    assert events == [index, index]
