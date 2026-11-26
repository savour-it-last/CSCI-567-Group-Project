from datasets import DatasetDict, load_dataset

from src.datasets.datasets import DatasetConfig


class DatasetDownloader:
    def download(
        self, config: DatasetConfig, data_files: dict[str, str] | None
    ) -> DatasetDict:
        downloaded = load_dataset(
            path=config.source,
            name=config.subset,
            revision=config.revision,
            data_files=data_files,
            trust_remote_code=config.trust_remote_code,
        )
        if not isinstance(downloaded, DatasetDict):
            raise TypeError(f"Expected named dataset splits: {config.source}")
        return downloaded
