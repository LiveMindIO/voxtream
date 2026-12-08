"""Select one inference device from process-visible PyTorch devices."""

from dataclasses import dataclass

import torch


@dataclass
class CUDADevice:
    device_id: int = 0

@dataclass
class XPUDevice:
    device_id: int = 0
    xpu_graphs: bool = True

@dataclass
class CPUDevice:
    num_threads: int | None = None


DeviceSelection = CUDADevice | XPUDevice | CPUDevice


@dataclass(frozen=True)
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
            case CUDADevice(device_id=index):
                kind, backend = "cuda", torch.cuda
            case XPUDevice(device_id=index):
                kind, backend = "xpu", torch.xpu

        if backend.is_available() and 0 <= index < backend.device_count():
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
    device_id = int(index) if separator else 0
    if backend == "cuda":
        return CUDADevice(device_id)
    if backend == "xpu":
        return XPUDevice(device_id)
    raise ValueError(f"Unsupported inference device: {text}")
