"""Select one inference device from process-visible PyTorch devices."""

from dataclasses import asdict, dataclass, field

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
    cpu_threads: int | None = None

    def __post_init__(self) -> None:
        if self.cpu_threads is not None and (
            type(self.cpu_threads) is not int or self.cpu_threads < 1
        ):
            raise ValueError("cpu_threads must be a positive integer or null")


DeviceSelection = CUDADevice | XPUDevice | CPUDevice


@dataclass(frozen=True)
class DeviceConfiguration:
    device_selection: DeviceSelection | None = None
    cpu_fallback: CPUDevice = field(default_factory=CPUDevice)

    @property
    def use_hardware_acceleration(self) -> bool:
        return self.resolve_device().type != "cpu"

    @property
    def cpu_device(self) -> CPUDevice:
        selection = self.device_selection
        if isinstance(selection, CPUDevice) and selection.cpu_threads is not None:
            return selection
        return self.cpu_fallback

    @classmethod
    def from_dict(cls, data: dict) -> "DeviceConfiguration":
        options = dict(data)
        match options.pop("device_selection", None):
            case None:
                selection = None
            case {"type": "cpu", **settings}:
                selection = CPUDevice(**settings)
            case {"type": "cuda", **settings}:
                selection = CUDADevice(**settings)
            case {"type": "xpu", **settings}:
                selection = XPUDevice(**settings)
            case _:
                raise ValueError("device_selection must be null or an object with type cpu, cuda, or xpu")
        if isinstance(selection, (CUDADevice, XPUDevice)) and (
            type(selection.device_id) is not int or selection.device_id < 0
        ):
            raise ValueError("device_id must be a non-negative integer")
        if isinstance(selection, XPUDevice) and not isinstance(selection.xpu_graphs, bool):
            raise ValueError("xpu_graphs must be a boolean")
        fallback = CPUDevice(**options.pop("cpu_fallback", {}))
        return cls(device_selection=selection, cpu_fallback=fallback, **options)

    def to_dict(self) -> dict:
        selection = self.device_selection
        match selection:
            case None:
                device = None
            case CPUDevice():
                device = {"type": "cpu", **asdict(selection)}
            case CUDADevice():
                device = {"type": "cuda", **asdict(selection)}
            case XPUDevice():
                device = {"type": "xpu", **asdict(selection)}
        result = {"device_selection": device}
        if self.cpu_fallback.cpu_threads is not None:
            result["cpu_fallback"] = asdict(self.cpu_fallback)
        return result

    def resolve_device(self) -> torch.device:
        return self.resolve_selection_and_device()[1]

    def resolve_selection_and_device(self) -> tuple[DeviceSelection, torch.device]:
        match self.device_selection:
            case None if torch.cuda.is_available():
                return CUDADevice(), torch.device("cuda", 0)
            case None if torch.xpu.is_available():
                return XPUDevice(), torch.device("xpu", 0)
            case None | CPUDevice():
                return self.cpu_device, torch.device("cpu")
            case CUDADevice(device_id=index) as selection:
                kind, backend = "cuda", torch.cuda
            case XPUDevice(device_id=index) as selection:
                kind, backend = "xpu", torch.xpu

        if backend.is_available() and 0 <= index < backend.device_count():
            return selection, torch.device(kind, index)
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
