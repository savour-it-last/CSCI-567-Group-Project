"""Exercise the configured production SpinQuant backend."""

from scripts.native_reproduction import NativeReproduction
from scripts.reproduction import ReproductionConfig


class SpinQuantReproductionConfig(ReproductionConfig):
    pass


class SpinQuantReproduction:
    def main(self) -> None:
        NativeReproduction.main("spinquant")


if __name__ == "__main__":
    SpinQuantReproduction().main()
