"""Minimal wrapper over the production OmniQuant CPU backend."""

from scripts.cpu_reproduction import CPUReproduction
from scripts.reproduction import ReproductionConfig


class OmniQuantReproductionConfig(ReproductionConfig):
    pass


class OmniQuantReproduction:
    def main(self) -> None:
        CPUReproduction.main("omniquant")


if __name__ == "__main__":
    OmniQuantReproduction().main()
