from datetime import datetime, timezone
from importlib import import_module
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, FiniteFloat, NonNegativeInt

from base import BaseObserver, EnvironmentMetrics


class ObservationSettings(BaseModel):
    synchronize_device: bool
    reset_cuda_peak_memory: bool


class ObservationMetrics(EnvironmentMetrics):
    phase: Literal["start", "end"]
    device: str
    device_synchronized: bool
    elapsed_seconds: FiniteFloat
    process_rss_bytes: NonNegativeInt
    process_cpu_user_seconds: FiniteFloat
    process_cpu_system_seconds: FiniteFloat
    process_threads: NonNegativeInt
    gpu_allocated_bytes: NonNegativeInt | None
    gpu_reserved_bytes: NonNegativeInt | None
    gpu_peak_allocated_bytes: NonNegativeInt | None
    gpu_driver_allocated_bytes: NonNegativeInt | None
    cuda_peak_scope: str | None
    torch_version: str


class EnvironmentObserver(BaseObserver):
    """Mandatory call-boundary snapshots; CUDA also supplies allocator peak memory."""

    def __init__(self, device: str, settings: ObservationSettings) -> None:
        self.device = device
        self.kind = device.split(":")[0]
        self.settings = settings
        self.torch = import_module("torch")
        self.process = import_module("psutil").Process()
        self.started: float | None = None
        self.samples: dict[datetime, EnvironmentMetrics] = {}

    def _synchronize(self) -> None:
        if self.settings.synchronize_device:
            if self.kind == "cuda":
                self.torch.cuda.synchronize(self.device)
            elif self.kind == "mps":
                self.torch.mps.synchronize()

    def _sample(self, phase: Literal["start", "end"]) -> None:
        if self.started is None:
            raise RuntimeError("Observer is not running")
        allocated = reserved = peak = driver = None
        if self.kind == "cuda":
            allocated = int(self.torch.cuda.memory_allocated(self.device))
            reserved = int(self.torch.cuda.memory_reserved(self.device))
            peak = int(self.torch.cuda.max_memory_allocated(self.device))
        elif self.kind == "mps":
            allocated = int(self.torch.mps.current_allocated_memory())
            driver = int(self.torch.mps.driver_allocated_memory())
        rss = int(self.process.memory_info().rss)
        cpu_times = self.process.cpu_times()
        self.samples[datetime.now(timezone.utc)] = ObservationMetrics(
            cpu_usage=float(self.process.cpu_percent(interval=None)),
            memory_usage=float(rss),
            gpu_usage=None,
            phase=phase,
            device=self.device,
            device_synchronized=self.settings.synchronize_device,
            elapsed_seconds=perf_counter() - self.started,
            process_rss_bytes=rss,
            process_cpu_user_seconds=float(cpu_times.user),
            process_cpu_system_seconds=float(cpu_times.system),
            process_threads=int(self.process.num_threads()),
            gpu_allocated_bytes=allocated,
            gpu_reserved_bytes=reserved,
            gpu_peak_allocated_bytes=peak,
            gpu_driver_allocated_bytes=driver,
            cuda_peak_scope=(
                "call"
                if self.settings.reset_cuda_peak_memory
                else "process_since_reset"
            )
            if self.kind == "cuda"
            else None,
            torch_version=str(self.torch.__version__),
        )

    def start(self) -> None:
        if self.started is not None:
            raise RuntimeError("Observer is already running")
        self._synchronize()
        if self.kind == "cuda" and self.settings.reset_cuda_peak_memory:
            self.torch.cuda.reset_peak_memory_stats(self.device)
        self.samples = {}
        self.started = perf_counter()
        self._sample("start")

    def stop(self) -> dict[datetime, EnvironmentMetrics]:
        if self.started is None:
            raise RuntimeError("Observer is not running")
        self._synchronize()
        self._sample("end")
        self.started = None
        return self.samples
