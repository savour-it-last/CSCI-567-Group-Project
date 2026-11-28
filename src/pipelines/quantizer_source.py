import hashlib
import logging
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import yaml
from pydantic import BaseModel

if TYPE_CHECKING:
    from src.models.config import TopLevelConfig


class QuantizerSourceSettings(BaseModel):
    path: Path
    url: str
    revision: str


class QuantizerSourcePipeline:
    """Explicit environment preparation and runtime provenance checks; no pip installs."""

    def __init__(self, source: QuantizerSourceSettings, root: Path, patch: str) -> None:
        self.source = source
        self.path = source.path if source.path.is_absolute() else root / source.path
        self.patch = Path(__file__).resolve().parents[2] / "environment/patches" / patch
        self.marker = self.path / ".cpu_quantizer_source.yaml"

    @classmethod
    def for_config(cls, config: "TopLevelConfig") -> "QuantizerSourcePipeline":
        from src.quantizers.omniquant_cpu import (
            OmniQuantCPUConfig,
            OmniQuantCPUQuantizer,
        )
        from src.quantizers.omniquant_cuda import (
            OmniQuantCUDAConfig,
            OmniQuantCUDAQuantizer,
        )
        from src.quantizers.spinquant_cpu import (
            SpinQuantCPUConfig,
            SpinQuantCPUQuantizer,
        )
        from src.quantizers.spinquant_cuda import (
            SpinQuantCUDAConfig,
            SpinQuantCUDAQuantizer,
        )

        recipe = config.quantization
        if isinstance(recipe, SpinQuantCPUConfig):
            patch = SpinQuantCPUQuantizer.PATCH
        elif isinstance(recipe, SpinQuantCUDAConfig):
            patch = SpinQuantCUDAQuantizer.PATCH
        elif isinstance(recipe, OmniQuantCUDAConfig):
            patch = OmniQuantCUDAQuantizer.PATCH
        elif isinstance(recipe, OmniQuantCPUConfig):
            patch = OmniQuantCPUQuantizer.PATCH
        else:
            raise ValueError("Select a native quantizer recipe for source preparation")
        return cls(recipe.settings.source, config.top_level_path, patch)

    def identity(self) -> dict[str, str]:
        return {
            "revision": self.source.revision,
            "patch_sha256": hashlib.sha256(self.patch.read_bytes()).hexdigest(),
        }

    def prepare(self) -> None:
        if self.marker.exists():
            self.validate()
            logging.warning("Quantizer source exists; skipping: %s", self.path)
            return
        if not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["git", "clone", self.source.url, str(self.path)], check=True
            )
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(self.path),
                    "checkout",
                    "--detach",
                    self.source.revision,
                ],
                check=True,
            )
        revision = subprocess.check_output(
            ["git", "-C", str(self.path), "rev-parse", "HEAD"], text=True
        ).strip()
        if revision != self.source.revision:
            raise ValueError("Source revision differs; select a fresh source path")
        for line in self.patch.read_text().splitlines():
            if line.startswith("+++ b/"):
                path = self.path / line.removeprefix("+++ b/")
                path.write_text(
                    "\n".join(row.rstrip() for row in path.read_text().splitlines())
                    + "\n"
                )
        subprocess.run(
            ["git", "-C", str(self.path), "apply", "--check", str(self.patch)],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(self.path), "apply", str(self.patch)], check=True
        )
        self.marker.write_text(yaml.safe_dump(self.identity()))

    def validate(self) -> None:
        if (
            not self.marker.exists()
            or yaml.safe_load(self.marker.read_text()) != self.identity()
        ):
            raise ValueError("Prepare the configured pinned quantizer source first")

    def activate(self) -> None:
        self.validate()
        # Both upstream projects use global package names. Matrix runs isolate cases
        # in separate processes; never evict modules from a live model's interpreter.
        existing = sys.modules.get("utils")
        if existing is not None and existing.__file__ is not None:
            if not Path(existing.__file__).is_relative_to(self.path):
                raise RuntimeError(
                    "A different quantizer is loaded; use one process per run"
                )
        sys.path.insert(0, str(self.path))
