from pathlib import Path

from huggingface_hub import snapshot_download

from src.models.config import ModelConfig


class ModelDownloader:
    def download(self, config: ModelConfig, destination: Path) -> None:
        snapshot_download(
            repo_id=config.source,
            revision=config.revision,
            local_dir=destination,
            allow_patterns=config.allow_patterns,
        )
