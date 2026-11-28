"""Minimal wrapper over the production OmniQuant CPU backend."""

from scripts.native_reproduction import NativeReproduction
from scripts.reproduction import ReproductionConfig


class OmniQuantReproductionConfig(ReproductionConfig):
    pass


class OmniQuantReproduction:
    def main(self) -> None:
        NativeReproduction.main("omniquant")


if __name__ == "__main__":
    OmniQuantReproduction().main()
