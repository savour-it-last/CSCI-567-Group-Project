"""Exercise the production CPU backend; the CUDA backend will be added separately."""

from scripts.cpu_reproduction import CPUReproduction
from scripts.reproduction import ReproductionConfig


class SpinQuantReproductionConfig(ReproductionConfig):
    pass


class SpinQuantReproduction:
    def main(self) -> None:
        CPUReproduction.main("spinquant")


if __name__ == "__main__":
    SpinQuantReproduction().main()
