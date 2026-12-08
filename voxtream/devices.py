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


@dataclass
class DeviceConfiguration:
    device_selection: DeviceSelection | None = None

    def resolve_device(self) -> torch.device:
        match self.device_selection:
            case None if torch.cuda.is_available():
                return torch.device("cuda", 0)
            case None if torch.xpu.is_available():
                return torch.device("xpu", 0)
            case CPUDevice(num_threads=n) if n is not None and n < 1:
                raise ValueError("num_threads must be positive")
            case None | CPUDevice():
                return torch.device("cpu")
            case CUDADevice(device_ids=ids):
                kind, backend = "cuda", torch.cuda
            case XPUDevice(device_ids=ids):
                kind, backend = "xpu", torch.xpu

        if ids is not None and any(index < 0 for index in ids):
            raise ValueError("device IDs must be non-negative")
        if backend.is_available():
            for index in range(backend.device_count()):
                if ids is None or index in ids:
                    return torch.device(kind, index)
        raise ValueError(f"No visible {kind.upper()} device matches {self.device_selection!r}")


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
