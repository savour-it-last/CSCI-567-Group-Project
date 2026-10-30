from datetime import datetime, timedelta

from base import BaseObserver, EnvironmentMetrics


class DummyObserver(BaseObserver):
    def start(self) -> None:
        """Observe system resources."""
        return None

    def stop(self) -> dict[datetime, EnvironmentMetrics]:
        """Return five dummy measurements, spaced one second apart."""
        start_time = datetime.now()

        return {
            start_time: EnvironmentMetrics(
                cpu_usage=10.0,
                memory_usage=1000.0,
                gpu_usage=20.0,
            ),
            start_time + timedelta(seconds=1): EnvironmentMetrics(
                cpu_usage=15.0,
                memory_usage=1050.0,
                gpu_usage=30.0,
            ),
            start_time + timedelta(seconds=2): EnvironmentMetrics(
                cpu_usage=25.0,
                memory_usage=1100.0,
                gpu_usage=50.0,
            ),
            start_time + timedelta(seconds=3): EnvironmentMetrics(
                cpu_usage=20.0,
                memory_usage=1080.0,
                gpu_usage=40.0,
            ),
            start_time + timedelta(seconds=4): EnvironmentMetrics(
                cpu_usage=12.0,
                memory_usage=1020.0,
                gpu_usage=25.0,
            ),
        }


observer_menu = {
    "dummy": DummyObserver(),
    # TODO: Add other observers. Each run uses one observer. But diff types are needed based on env maybe?
}
