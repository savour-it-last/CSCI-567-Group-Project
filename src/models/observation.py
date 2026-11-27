from typing import Literal

from pydantic import BaseModel, FiniteFloat, NonNegativeInt

ObservationMetric = Literal[
    "cpu_usage",
    "process_memory",
    "process_cpu_time",
    "process_threads",
    "gpu_memory",
    "gpu_utilization",
    "gpu_memory_io",
    "gpu_temperature",
    "gpu_power",
    "gpu_clock",
]


class ObservationMetrics(BaseModel):
    environment_id: str
    sample_index: NonNegativeInt
    phase: Literal["start", "sample", "end"]
    device: str
    device_synchronized: bool
    elapsed_seconds: FiniteFloat
    cpu_usage: FiniteFloat | None = None
    call_cpu_usage: FiniteFloat | None = None
    memory_usage: FiniteFloat | None = None
    gpu_usage: FiniteFloat | None = None
    process_rss_bytes: NonNegativeInt | None = None
    process_vms_bytes: NonNegativeInt | None = None
    process_cpu_user_seconds: FiniteFloat | None = None
    process_cpu_system_seconds: FiniteFloat | None = None
    process_threads: NonNegativeInt | None = None
    gpu_allocated_bytes: NonNegativeInt | None = None
    gpu_reserved_bytes: NonNegativeInt | None = None
    gpu_peak_allocated_bytes: NonNegativeInt | None = None
    gpu_driver_allocated_bytes: NonNegativeInt | None = None
    gpu_memory_io_percent: FiniteFloat | None = None
    gpu_temperature_celsius: FiniteFloat | None = None
    gpu_power_watts: FiniteFloat | None = None
    gpu_clock_mhz: FiniteFloat | None = None
    cuda_peak_scope: str | None = None
    torch_version: str | None = None
    unavailable_metrics: str = ""


class ObservationColumns:
    # Groups are config choices; values are the flat numeric fields they produce.
    GROUPS: dict[ObservationMetric, tuple[str, ...]] = {
        "cpu_usage": ("cpu_usage",),
        "process_memory": ("process_rss_bytes", "process_vms_bytes"),
        "process_cpu_time": ("process_cpu_user_seconds", "process_cpu_system_seconds"),
        "process_threads": ("process_threads",),
        "gpu_memory": (
            "gpu_allocated_bytes",
            "gpu_reserved_bytes",
            "gpu_peak_allocated_bytes",
            "gpu_driver_allocated_bytes",
        ),
        "gpu_utilization": ("gpu_usage",),
        "gpu_memory_io": ("gpu_memory_io_percent",),
        "gpu_temperature": ("gpu_temperature_celsius",),
        "gpu_power": ("gpu_power_watts",),
        "gpu_clock": ("gpu_clock_mhz",),
    }

    @classmethod
    def selected(cls, metrics: list[ObservationMetric]) -> list[str]:
        return [
            "timestamp",
            "elapsed_seconds",
            "unavailable_metrics",
            *[field for metric in metrics for field in cls.GROUPS[metric]],
        ]

    @classmethod
    def is_sample_column(cls, name: str) -> bool:
        parts = name.split("_", 2)
        return (
            len(parts) == 3
            and parts[0] in {"sample", "second"}
            and parts[1].isdigit()
            and int(parts[1]) > 0
            and parts[2] in cls.selected(list(cls.GROUPS))
        )
