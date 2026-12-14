import random
from collections import defaultdict

from pydantic import BaseModel, PositiveInt


class SubsetSelection(BaseModel):
    split: str
    size: PositiveInt
    stratify_column: str | None = None


class DatasetSubsetSelector:
    """Choose source row positions; file I/O belongs to the pipeline runner."""

    @staticmethod
    def select(
        population_size: int,
        size: int,
        seed: int,
        strata: list[str] | None = None,
    ) -> list[int]:
        if not 0 < size <= population_size:
            raise ValueError(
                "Subset size must be positive and no larger than the split"
            )
        if strata is None:
            return sorted(random.Random(seed).sample(range(population_size), size))
        if len(strata) != population_size:
            raise ValueError("Strata must cover every source row")
        groups: dict[str, list[int]] = defaultdict(list)
        for index, label in enumerate(strata):
            groups[label].append(index)
        labels = sorted(groups)
        # Largest-remainder allocation keeps the exact requested total and the
        # source proportions. Stable label ordering breaks allocation ties.
        counts = {
            label: size * len(groups[label]) // population_size for label in labels
        }
        remainder_order = sorted(
            labels,
            key=lambda label: -(size * len(groups[label]) % population_size),
        )
        for label in remainder_order[: size - sum(counts.values())]:
            counts[label] += 1
        generator = random.Random(seed)
        return sorted(
            index
            for label in labels
            for index in generator.sample(groups[label], counts[label])
        )
