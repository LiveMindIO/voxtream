from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from voxtream import generator
from voxtream.config import CUDADevice, XPUDevice


@pytest.mark.parametrize("head", ["mog", "ar"])
@pytest.mark.parametrize(
    "compile,selection,acoustic,phone",
    [
        (False, CUDADevice(), True, True),
        (True, CUDADevice(), False, True),
        (False, XPUDevice(1), True, False),
        (True, XPUDevice(1), True, False),
        (False, XPUDevice(1, xpu_graphs=True), True, False),
        (True, XPUDevice(xpu_graphs=False), False, False),
        (False, XPUDevice(xpu_graphs=False), False, False),
    ],
)
def test_accelerator_execution(monkeypatch, head, compile, selection, acoustic, phone):
    monkeypatch.delenv("NO_CUDA_GRAPH", raising=False)
    backend = selection.type
    speaker = generator.SpeechGenerator.__new__(generator.SpeechGenerator)
    probe = Mock(return_value=True)
    monkeypatch.setattr(generator, "xpu_graphs_supported", probe)
    speaker.config = SimpleNamespace(phone_kv_cache=True)
    speaker.ctx = SimpleNamespace(dtype=torch.bfloat16, batch_size=2, device="xpu:1")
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

    def graph(step):
        return f"graph:{step}"

    monkeypatch.setattr(torch, "compile", compile_step)
    monkeypatch.setattr(generator, "Graphed", graph)
    patch_cache = Mock()
    monkeypatch.setattr(generator, "patch_kv_cache_for_graph", patch_cache)
    speaker._configure_execution(selection, compile)
    if backend == "xpu" and selection.xpu_graphs is None:
        probe.assert_called_once_with(torch.device("xpu:1"))
    else:
        probe.assert_not_called()

    compiled = "compiled:" if compile else ""
    graphed = "graph:" if acoustic else ""
    assert model._temp_former == graphed + compiled + "temporal"
    assert model._dep_former == (graphed if head == "ar" else "") + compiled + "depth"
    assert model.mog_decoding_kwargs.called == (head == "mog" and acoustic)
    assert model.phone_sink_attention.enable_graph.called == phone
    assert patch_cache.called == acoustic
    assert speaker._mimi_graphs == (backend == "cuda" or acoustic)
