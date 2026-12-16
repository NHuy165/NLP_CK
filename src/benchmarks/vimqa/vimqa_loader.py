from collections.abc import Mapping

from src.benchmarks.core.benchmark_loader import (
    BenchmarkLoader,
    BenchmarkSelection,
)
from src.benchmarks.core.benchmark_sample import BenchmarkSample
from src.benchmarks.core.row_utils import (
    answer_text,
    first_text,
    flatten_context,
)


class VIMQALoader(BenchmarkLoader):
    def load(
        self,
        limit: int | None,
        cache_dir: str | None,
        selection: BenchmarkSelection,
    ) -> list[BenchmarkSample]:
        from datasets import load_dataset

        dataset = load_dataset(
            "nguyenlab/vimqa",
            "default",
            split=selection.split,
            cache_dir=cache_dir,
        )
        samples: list[BenchmarkSample] = []
        for index, row in enumerate(dataset):
            if not isinstance(row, Mapping):
                raise ValueError(f"VIMQA row {index} must be a mapping.")
            sample_id = str(row.get("id", index))
            samples.append(
                BenchmarkSample(
                    sample_id=sample_id,
                    question=first_text(row, "question"),
                    context=flatten_context(row.get("context")),
                    options={},
                    answer_key=answer_text(row.get("answer")),
                )
            )
            if limit is not None and len(samples) >= limit:
                break
        return samples
