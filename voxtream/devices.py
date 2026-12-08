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
    pass


DeviceSelection = CUDADevice | XPUDevice | CPUDevice


@dataclass(frozen=True)
class DeviceConfiguration:
    device_selection: DeviceSelection | None = None
    cpu_threads: int | None = None

    def __post_init__(self) -> None:
        if self.cpu_threads is not None and (
            type(self.cpu_threads) is not int or self.cpu_threads < 1
        ):
            raise ValueError("cpu_threads must be a positive integer or null")

    @classmethod
    def from_dict(cls, data: dict) -> "DeviceConfiguration":
        options = dict(data)
        name = options.pop("device_selection", None)
        if name is not None and not isinstance(name, str):
            raise ValueError("device_selection must be a device name or null")
        selection = parse_device(name) if name is not None else None
        if "xpu_graphs" in options:
            graphs = options.pop("xpu_graphs")
            if not isinstance(selection, XPUDevice) or not isinstance(graphs, bool):
                raise ValueError("xpu_graphs requires an XPU selection and a boolean value")
            selection = XPUDevice(selection.device_id, xpu_graphs=graphs)
        return cls(device_selection=selection, **options)

    def to_dict(self) -> dict:
        options = {"cpu_threads": self.cpu_threads}
        match self.device_selection:
            case None:
                device = "auto"
            case CPUDevice():
                device = "cpu"
            case CUDADevice(device_id=index):
                device = f"cuda:{index}"
            case XPUDevice(device_id=index, xpu_graphs=graphs):
                device = f"xpu:{index}"
                options["xpu_graphs"] = graphs
        return {"device_selection": device, **options}

    def resolve_device(self) -> torch.device:
        match self.device_selection:
            case None if torch.cuda.is_available():
                return torch.device("cuda", 0)
            case None if torch.xpu.is_available():
                return torch.device("xpu", 0)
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
