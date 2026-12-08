"""Select one inference device from process-visible PyTorch devices."""

from dataclasses import dataclass

import torch


@dataclass
class CUDADevice:
    device_ids: set[int] | None = None


@dataclass
class XPUDevice:
    device_ids: set[int] | None = None


@dataclass
class CPUDevice:
    num_threads: int | None = None


DeviceSelection = CUDADevice | XPUDevice | CPUDevice


def resolve_device(selection: DeviceSelection | None) -> torch.device:
    if selection is None:
        if torch.cuda.is_available():
            selection = CUDADevice()
        elif torch.xpu.is_available():
            selection = XPUDevice()
        else:
            selection = CPUDevice()
    if isinstance(selection, CPUDevice):
        if selection.num_threads is not None and selection.num_threads < 1:
            raise ValueError("num_threads must be positive")
        return torch.device("cpu")

    if isinstance(selection, CUDADevice):
        kind, backend = "cuda", torch.cuda
    elif isinstance(selection, XPUDevice):
        kind, backend = "xpu", torch.xpu
    else:
        raise TypeError(f"Unsupported device selection: {selection!r}")
    ids = selection.device_ids
    if ids is not None and any(index < 0 for index in ids):
        raise ValueError("device IDs must be non-negative")
    if backend.is_available():
        for index in range(backend.device_count()):
            if ids is None or index in ids:
                return torch.device(kind, index)
    raise ValueError(f"No visible {kind.upper()} device matches {selection!r}")


def parse_device(text: str) -> DeviceSelection | None:
    if text == "auto":
        return None
    if text == "cpu":
        return CPUDevice()
    backend, separator, index = text.partition(":")
    if separator and not index.isdecimal():
        raise ValueError(f"Invalid device index: {text}")
    ids = {int(index)} if separator else None
    if backend == "cuda":
        return CUDADevice(ids)
    if backend == "xpu":
        return XPUDevice(ids)
    raise ValueError(f"Unsupported inference device: {text}")
