from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from voxtream import generator
from voxtream.config import CUDADevice, XPUDevice


@pytest.mark.parametrize("head", ["mog", "ar"])
@pytest.mark.parametrize(
    "backend,compile,selection,acoustic,phone",
    [
        ("cuda", False, CUDADevice(None), True, True),
        ("cuda", True, CUDADevice(None), False, True),
        ("xpu", False, XPUDevice(None), True, True),
        ("xpu", True, XPUDevice(None), True, True),
        ("xpu", True, XPUDevice(None, xpu_graphs=False), False, False),
        ("xpu", False, XPUDevice(None, xpu_graphs=False), False, False),
    ],
)
def test_accelerator_execution(
    monkeypatch, head, backend, compile, selection, acoustic, phone
):
    speaker = generator.SpeechGenerator.__new__(generator.SpeechGenerator)
    probe = Mock(return_value=True)
    monkeypatch.setattr(XPUDevice, "_supports_xpu_graphs", probe)
    speaker.config = SimpleNamespace(phone_kv_cache=True)
    speaker.ctx = SimpleNamespace(dtype=torch.bfloat16, batch_size=2)
    model = speaker.model = Mock()
    model.config.dep_former_head = head
    model.mog_decoding_kwargs.return_value = {}
    model._temp_former = "temporal"
    model._dep_former = "depth"
    model._dep_former_init = "initial"

    mode = "max-autotune" if backend == "cuda" else "default"

    def compile_step(step, **kwargs):
        assert kwargs == {"dynamic": False, "mode": mode}
        return f"compiled:{step}"

    def graph(step, graph_device):
        assert graph_device == backend
        return f"graph:{step}"

    monkeypatch.setattr(torch, "compile", compile_step)
    monkeypatch.setattr(generator, "CUDAGraphed", graph)
    patch_cache = Mock()
    monkeypatch.setattr(generator, "patch_kv_cache_for_cuda_graph", patch_cache)
    speaker._configure_execution(selection, compile)
    assert probe.called == (backend == "xpu" and selection.xpu_graphs is None)

    compiled = "compiled:" if compile else ""
    graphed = "graph:" if acoustic else ""
    assert model._temp_former == graphed + compiled + "temporal"
    assert model._dep_former == (graphed if head == "ar" else "") + compiled + "depth"
    assert model.mog_decoding_kwargs.called == (head == "mog" and acoustic)
    assert model.phone_sink_attention.enable_graph.called == phone
    assert patch_cache.called == acoustic
