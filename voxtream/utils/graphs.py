"""Replay fixed-shape inference steps on the generator's current device."""

from contextlib import contextmanager
from typing import Callable, Generic, Iterator, TypeAlias, TypeVar

import torch

T = TypeVar("T")

Graph: TypeAlias = "torch.cuda.CUDAGraph | torch.accelerator.Graph"


def xpu_graphs_supported(device: torch.device) -> bool:
    """Test the selected XPU without advancing any streaming state."""
    if not hasattr(getattr(torch, "accelerator", None), "Graph"):
        return False
    probe = torch.zeros(1, device=device)
    try:
        with _capture(device) as graph:
            probe.add_(1)
    except RuntimeError as exc:
        if "UR_DEVICE_INFO_GRAPH_RECORD_AND_REPLAY_SUPPORT_EXP" in str(exc):
            return False
        raise
    graph.replay()
    return probe.item() == 1


@contextmanager
def _capture(device: torch.device) -> Iterator[Graph]:
    if device.type == "cuda":
        # PyTorch 2.15 exposes accelerator.Graph but rejects CUDA at construction.
        cuda_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cuda_graph, stream=torch.cuda.Stream(device=device)):
            yield cuda_graph
    elif device.type == "xpu" and hasattr(torch.accelerator, "Graph"):
        graph = torch.accelerator.Graph()
        with torch.Stream(device=device), graph:
            yield graph
    else:
        raise RuntimeError(f"No graph capture support for {device}")


class Graphed(Generic[T]):
    """Warm up on one real call; subsequent outputs share storage until reset.

    Inputs must be positional tensors. Bind constant arguments before wrapping.
    Reset if the step's captured state buffers are replaced, not when cleared in place.
    """

    def __init__(self, step: Callable[..., T]):
        self.step = step
        self.reset()

    def reset(self) -> None:
        self._warm = False
        self._recording: tuple[Graph, tuple[torch.Tensor, ...], T] | None = None

    def __call__(self, *args: torch.Tensor) -> T:
        device = args[0].device
        if not self._warm:
            result = self.step(*args)
            self._warm = True
            return result
        if self._recording is None:
            if any(arg.device != device for arg in args):
                raise ValueError("All graph inputs must be on the same device")
            inputs = tuple(arg.clone() for arg in args)
            with _capture(device) as graph:
                output = self.step(*inputs)
            self._recording = graph, inputs, output
        else:
            graph, inputs, output = self._recording
            for source, target in zip(args, inputs, strict=True):
                if (
                    source.shape != target.shape
                    or source.dtype != target.dtype
                    or source.device != target.device
                ):
                    raise ValueError("Graph input shape, dtype or device changed")
                target.copy_(source)
        graph.replay()
        return output
