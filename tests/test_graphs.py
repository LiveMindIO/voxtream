from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch

from voxtream.utils import graphs


def test_cuda_uses_cuda_graph_even_when_generic_api_exists(monkeypatch):
    device = torch.device("cuda:1")
    recording = object()
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: recording)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: device)

    def capture(graph, *, stream):
        assert graph is recording and stream == device
        return nullcontext()

    monkeypatch.setattr(torch.cuda, "graph", capture)
    with graphs._capture(device) as graph:
        assert graph is recording


def test_xpu_detection_only_handles_unsupported_capture(monkeypatch):
    if not hasattr(getattr(torch, "accelerator", None), "Graph"):
        pytest.skip("requires the accelerator graph API")

    def fail(device):
        raise RuntimeError(message)

    monkeypatch.setattr(graphs, "_capture", fail)
    message = "UR_DEVICE_INFO_GRAPH_RECORD_AND_REPLAY_SUPPORT_EXP"
    assert not graphs.xpu_graphs_supported(torch.device("cpu"))
    message = "out of memory"
    with pytest.raises(RuntimeError, match=message):
        graphs.xpu_graphs_supported(torch.device("cpu"))


@pytest.fixture
def recordings(monkeypatch):
    replays = []

    class Recording:
        def replay(self):
            replays.append(self)

    @contextmanager
    def capture(device):
        yield Recording()

    monkeypatch.setattr(graphs, "_capture", capture)
    return replays


def test_real_warmup_and_static_buffers(recordings):
    calls = []

    def step(x):
        calls.append(x)
        return (x, x[:1])

    run = graphs.Graphed(step)
    x = torch.tensor([1])
    assert run(x)[0] is x
    assert not recordings
    captured = run(x)
    assert captured[0] is not x
    assert run(torch.tensor([3])) is captured
    assert captured[1].item() == 3
    assert len(calls) == len(recordings) == 2
    assert recordings[0] is recordings[1]
    run.reset()
    assert run(x)[0] is x
    assert run(x)[0] is not captured[0]
    assert recordings[2] is not recordings[0]


@pytest.mark.parametrize(
    "args",
    [
        (torch.ones(2),),
        (torch.ones(1, dtype=torch.float64),),
        (torch.ones(1, device="meta"),),
        (torch.ones(1), torch.ones(1)),
    ],
)
def test_mismatched_inputs_never_replay(recordings, args):
    run = graphs.Graphed(lambda x: x)
    run(torch.ones(1))
    run(torch.ones(1))
    with pytest.raises(ValueError):
        run(*args)
    assert len(recordings) == 1


@pytest.fixture
def accelerator():
    if not hasattr(torch, "accelerator") or not torch.accelerator.is_available():
        pytest.skip("requires an accelerator")
    device = torch.accelerator.current_accelerator()
    if device.type not in {"cuda", "xpu"}:
        pytest.skip("requires CUDA or XPU")
    if device.type == "xpu" and not graphs.xpu_graphs_supported(device):
        pytest.skip("requires graph-capable XPU")
    return device


def test_stateful_replay_on_hardware(accelerator):
    cache = torch.zeros(4, device=accelerator)
    calls = []

    def step(x):
        calls.append(True)
        cache.add_(x)
        return cache * 2, cache + 3

    run = graphs.Graphed(step)
    for _ in range(2):
        cache.zero_()
        total = 0
        for i in range(1, 5):
            total += i
            twice, plus_three = run(torch.full_like(cache, i))
            assert (twice == total * 2).all()
            assert (plus_three == total + 3).all()
    assert len(calls) == 2


@pytest.mark.parametrize("device", ["cpu", "accelerator"])
@torch.inference_mode()
def test_mimi_frame_history_across_resets(device, request):
    from voxtream.utils.generator.runtime import MimiFrameDecoder

    if device == "accelerator":
        device = request.getfixturevalue("accelerator")
    history = torch.zeros(1, 1, 2, device=device)

    def dequantize(codes):
        return codes.sum(dim=1, keepdim=True).float()

    codec = SimpleNamespace(
        decode_latent=dequantize,
        quantizer=SimpleNamespace(
            rvq_first=SimpleNamespace(decode=dequantize),
            rvq_rest=SimpleNamespace(output_proj=lambda x: x * 3),
        ),
        _to_encoder_framerate=lambda x: x.repeat_interleave(2, dim=-1),
        decoder_transformer=lambda x: (x + 1,),
        decoder=lambda x: history.add_(x).clone(),
    )
    decode = MimiFrameDecoder(codec, latent_scale=2.0, use_graphs=device != "cpu")
    for _ in range(2):
        history.zero_()
        total = 0
        for i in range(1, 5):
            codes = torch.tensor([[[i], [2]]], device=device)
            latent = torch.full((1, 1, 1), float(i), device=device)
            total += i + 2 + 1
            assert (decode(codes) == total).all()
            total += i + 6 * i + 1
            assert (decode(codes[:, :1], latent) == total).all()
