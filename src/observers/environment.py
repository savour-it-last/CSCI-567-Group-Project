import os
import platform
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from importlib import import_module, metadata
from pathlib import Path
from threading import Event
from time import perf_counter
from types import ModuleType
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field, PositiveFloat

from src.models.base import BaseCallObserver
from src.models.observation import ObservationMetric, ObservationMetrics


class ObservationDefaults:
    MILLIWATTS_PER_WATT = 1000

    @staticmethod
    def metrics() -> list[ObservationMetric]:
        return [
            "cpu_usage",
            "process_memory",
            "process_cpu_time",
            "process_threads",
            "gpu_memory",
        ]

    @staticmethod
    def packages() -> list[str]:
        return [
            "torch",
            "transformers",
            "accelerate",
            "datasets",
            "huggingface-hub",
            "psutil",
            "calflops",
            "nvidia-ml-py",
        ]


class ObservationFiles(BaseModel):
    # null places each sidecar beside the result, sharing its filename stem.
    environment_file: Path | None = None


class MetadataSettings(BaseModel):
    hardware: bool = True
    model: bool = True
    software: bool = True
    source: bool = True
    resolved_config: bool = True
    source_commit: str | None = None
    package_versions: list[str] | Literal["all"] = Field(
        default_factory=ObservationDefaults.packages
    )
    environment_variables: list[str] = Field(default_factory=list)


class ObservationSettings(BaseModel):
    synchronize_device: bool
    reset_cuda_peak_memory: bool
    # null retains boundary-only observation. Never wait to pad a short call.
    sampling_interval_seconds: PositiveFloat | None = None
    metrics: list[ObservationMetric] = Field(
        default_factory=ObservationDefaults.metrics
    )
    unavailable_metrics: Literal["error", "record_null"] = "record_null"
    metadata: MetadataSettings = Field(default_factory=MetadataSettings)
    files: ObservationFiles = Field(default_factory=ObservationFiles)


class EnvironmentObserver(BaseCallObserver):
    """Return all readings for one call; no file I/O or per-poll GPU sync."""

    def __init__(self, device: str, settings: ObservationSettings) -> None:
        if len(settings.metrics) != len(set(settings.metrics)):
            raise ValueError("Duplicate observation metrics")
        self.device, self.kind = device, device.split(":")[0]
        self.settings = settings
        self.torch = import_module("torch")
        self.psutil = import_module("psutil")
        self.process = self.psutil.Process()
        self._call_process = self.psutil.Process()
        self.environment_id = uuid4().hex
        self.started: float | None = None
        self.samples: dict[datetime, ObservationMetrics] = {}
        self._stop = Event()
        self._executor: ThreadPoolExecutor | None = None
        self._future: Future[None] | None = None
        self._nvml: ModuleType | None = None
        self._sample_index = 0

    def _synchronize(self) -> None:
        if self.settings.synchronize_device:
            if self.kind == "cuda":
                self.torch.cuda.synchronize(self.device)
            elif self.kind == "mps":
                self.torch.mps.synchronize()

    def _unavailable(self, metric: str, reason: str, missing: list[str]) -> None:
        if self.settings.unavailable_metrics == "error":
            raise RuntimeError(f"Observation metric {metric} unavailable: {reason}")
        missing.append(f"{metric}: {reason}")

    def _sensor(self, metric: str, method: str, missing: list[str]) -> float | None:
        if self.kind != "cuda":
            self._unavailable(metric, f"unsupported_device={self.kind}", missing)
            return None
        if self._nvml is None:
            try:
                self._nvml = import_module("pynvml")
            except ModuleNotFoundError as error:
                if error.name != "pynvml":
                    raise
                self._unavailable(metric, "nvidia-ml-py is not installed", missing)
                return None
        try:
            value = getattr(self.torch.cuda, method)(self.device)
            if value is None:
                self._unavailable(metric, "sensor returned no value", missing)
                return None
            return float(value)
        except (self._nvml.NVMLError, RuntimeError, ModuleNotFoundError) as error:
            # Only expected NVML capability errors obey record_null. Other
            # programming/CUDA failures propagate, including worker failures.
            self._unavailable(metric, str(error), missing)
            return None

    def _sample(self, phase: Literal["start", "sample", "end"]) -> None:
        if self.started is None:
            raise RuntimeError("Observer is not running")
        metrics = self.settings.metrics
        missing: list[str] = []
        sample = ObservationMetrics(
            environment_id=self.environment_id,
            sample_index=self._sample_index,
            phase=phase,
            device=self.device,
            device_synchronized=self.settings.synchronize_device
            if phase != "sample"
            else False,
            elapsed_seconds=perf_counter() - self.started,
            torch_version=str(self.torch.__version__)
            if self.settings.metadata.software
            else None,
        )
        if "cpu_usage" in metrics:
            # start() primes the counter; the first snapshot is not a fake 0%.
            sample.cpu_usage = (
                None
                if phase == "start"
                else float(self.process.cpu_percent(interval=None))
            )
            if phase == "end":
                sample.call_cpu_usage = float(
                    self._call_process.cpu_percent(interval=None)
                )
        if "process_memory" in metrics:
            memory = self.process.memory_info()
            sample.process_rss_bytes = int(memory.rss)
            sample.process_vms_bytes = int(memory.vms)
            sample.memory_usage = float(sample.process_rss_bytes)
        if "process_cpu_time" in metrics:
            times = self.process.cpu_times()
            sample.process_cpu_user_seconds = float(times.user)
            sample.process_cpu_system_seconds = float(times.system)
        if "process_threads" in metrics:
            sample.process_threads = int(self.process.num_threads())
        if "gpu_memory" in metrics:
            if self.kind == "cuda":
                sample.gpu_allocated_bytes = int(
                    self.torch.cuda.memory_allocated(self.device)
                )
                sample.gpu_reserved_bytes = int(
                    self.torch.cuda.memory_reserved(self.device)
                )
                sample.gpu_peak_allocated_bytes = int(
                    self.torch.cuda.max_memory_allocated(self.device)
                )
                sample.cuda_peak_scope = (
                    "call"
                    if self.settings.reset_cuda_peak_memory
                    else "process_since_reset"
                )
            elif self.kind == "mps":
                sample.gpu_allocated_bytes = int(
                    self.torch.mps.current_allocated_memory()
                )
                sample.gpu_driver_allocated_bytes = int(
                    self.torch.mps.driver_allocated_memory()
                )
                self._unavailable(
                    "gpu_peak_allocated_bytes",
                    "MPS has no CUDA allocator peak",
                    missing,
                )
            else:
                self._unavailable(
                    "gpu_memory", f"unsupported_device={self.kind}", missing
                )
        if "gpu_utilization" in metrics:
            sample.gpu_usage = self._sensor("gpu_utilization", "utilization", missing)
        if "gpu_memory_io" in metrics:
            sample.gpu_memory_io_percent = self._sensor(
                "gpu_memory_io", "memory_usage", missing
            )
        if "gpu_temperature" in metrics:
            sample.gpu_temperature_celsius = self._sensor(
                "gpu_temperature", "temperature", missing
            )
        if "gpu_power" in metrics:
            power = self._sensor("gpu_power", "power_draw", missing)
            sample.gpu_power_watts = (
                None
                if power is None
                else power / ObservationDefaults.MILLIWATTS_PER_WATT
            )  # NVML reports milliwatts.
        if "gpu_clock" in metrics:
            sample.gpu_clock_mhz = self._sensor("gpu_clock", "clock_rate", missing)
        sample.unavailable_metrics = "; ".join(missing)
        sample.elapsed_seconds = perf_counter() - self.started
        sample = ObservationMetrics.model_validate(sample.model_dump())
        timestamp = datetime.now(timezone.utc)
        self._sample_index += 1
        self.samples[timestamp] = sample

    def _sample_periodically(self) -> None:
        interval = self.settings.sampling_interval_seconds
        assert interval is not None
        while not self._stop.wait(interval):
            self._sample("sample")

    def start(self) -> None:
        if self.started is not None:
            raise RuntimeError("Observer is already running")
        self._synchronize()
        if self.kind == "cuda" and self.settings.reset_cuda_peak_memory:
            self.torch.cuda.reset_peak_memory_stats(self.device)
        self.samples = {}
        self._sample_index = 0
        self._stop.clear()
        self._future = None
        if "cpu_usage" in self.settings.metrics:
            self.process.cpu_percent(interval=None)
            self._call_process.cpu_percent(interval=None)
        self.started = perf_counter()
        try:
            self._sample("start")
            if self.settings.sampling_interval_seconds is not None:
                self._executor = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="observation"
                )
                self._future = self._executor.submit(self._sample_periodically)
        except Exception:
            # A failed initial sample must not leave an active observer behind.
            self._stop.set()
            if self._executor is not None:
                self._executor.shutdown(wait=True)
                self._executor = None
            self.started = None
            raise

    def stop(self) -> dict[datetime, ObservationMetrics]:
        if self.started is None:
            raise RuntimeError("Observer is not running")
        try:
            self._synchronize()
            self._stop.set()
            if self._future is not None:
                self._future.result()  # Re-raise worker errors in the calling thread.
            self._sample("end")
            return self.samples
        finally:
            self._stop.set()
            if self._executor is not None:
                self._executor.shutdown(wait=True)
                self._executor = None
            self._future = None
            self.started = None

    @staticmethod
    def _text(value: object) -> str | None:
        return None if value is None else str(value)

    def metadata_values(self) -> dict[str, str | None]:
        selected = self.settings.metadata
        values: dict[str, str | None] = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "process_id": str(os.getpid()),
            "device": self.device,
        }
        if selected.hardware:
            psutil = self.psutil
            values.update(
                {
                    "hardware.hostname": platform.node(),
                    "hardware.os": platform.platform(),
                    "hardware.machine": platform.machine(),
                    "hardware.cpu": platform.processor() or None,
                    "hardware.logical_cpus": self._text(psutil.cpu_count(logical=True)),
                    "hardware.physical_cpus": self._text(
                        psutil.cpu_count(logical=False)
                    ),
                    "hardware.system_memory_bytes": str(psutil.virtual_memory().total),
                }
            )
            if self.kind == "cuda":
                properties = self.torch.cuda.get_device_properties(self.device)
                values.update(
                    {
                        "hardware.gpu_name": str(properties.name),
                        "hardware.gpu_total_memory_bytes": str(properties.total_memory),
                        "hardware.gpu_compute_capability": f"{properties.major}.{properties.minor}",
                        "hardware.gpu_uuid": str(getattr(properties, "uuid", ""))
                        or None,
                    }
                )
                try:
                    nvml = import_module("pynvml")
                except ModuleNotFoundError as error:
                    if error.name != "pynvml":
                        raise
                    values["hardware.nvidia_driver"] = None
                else:
                    try:
                        nvml.nvmlInit()
                        version = nvml.nvmlSystemGetDriverVersion()
                        values["hardware.nvidia_driver"] = (
                            version.decode()
                            if isinstance(version, bytes)
                            else str(version)
                        )
                    except nvml.NVMLError:
                        values["hardware.nvidia_driver"] = None
        if selected.software:
            installed = {
                str(dist.metadata["Name"]).lower().replace("_", "-"): dist.version
                for dist in metadata.distributions()
            }
            values.update(
                {
                    "software.python": sys.version,
                    "software.torch": str(self.torch.__version__),
                    "software.torch_initial_seed": str(self.torch.initial_seed()),
                    "software.default_dtype": str(self.torch.get_default_dtype()),
                    "software.float32_matmul_precision": str(
                        self.torch.get_float32_matmul_precision()
                    ),
                    "software.deterministic_algorithms": str(
                        self.torch.are_deterministic_algorithms_enabled()
                    ),
                    "software.cudnn_allow_tf32": str(
                        self.torch.backends.cudnn.allow_tf32
                    ),
                    "software.cuda_runtime": str(self.torch.version.cuda)
                    if self.torch.version.cuda is not None
                    else None,
                    "software.torch_threads": str(self.torch.get_num_threads()),
                    "software.torch_interop_threads": str(
                        self.torch.get_num_interop_threads()
                    ),
                    "software.cudnn": self._text(self.torch.backends.cudnn.version()),
                    "software.cudnn_benchmark": str(
                        self.torch.backends.cudnn.benchmark
                    ),
                    "software.cudnn_deterministic": str(
                        self.torch.backends.cudnn.deterministic
                    ),
                    "software.matmul_allow_tf32": str(
                        self.torch.backends.cuda.matmul.allow_tf32
                    ),
                }
            )
            packages = (
                sorted(installed)
                if selected.package_versions == "all"
                else selected.package_versions
            )
            values.update(
                {
                    f"software.package.{name}": installed.get(
                        name.lower().replace("_", "-")
                    )
                    for name in packages
                }
            )
        values.update(
            {
                f"environment.{name}": os.environ.get(name)
                for name in selected.environment_variables
            }
        )
        return values
