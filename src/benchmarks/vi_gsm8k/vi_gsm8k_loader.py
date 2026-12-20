from collections.abc import Mapping

from src.benchmarks.core.benchmark_loader import (
    BenchmarkLoader,
    BenchmarkSelection,
)
from src.benchmarks.core.benchmark_sample import BenchmarkSample
from src.benchmarks.core.row_utils import answer_text, first_text


class ViGSM8KLoader(BenchmarkLoader):
    # Resolved from https://huggingface.co/api/datasets/hllj/vi_gsm8k.
    dataset_id = "hllj/vi_gsm8k"
    dataset_revision = "ea73073230d47321ee7f3b7e54934b827e13237a"

    def load(
        self,
        limit: int | None,
        cache_dir: str | None,
        selection: BenchmarkSelection,
    ) -> list[BenchmarkSample]:
        from datasets import load_dataset

        dataset = load_dataset(
            "hllj/vi_gsm8k",
            "default",
            split=selection.split,
            cache_dir=cache_dir,
            revision=self.dataset_revision,
        )
        samples: list[BenchmarkSample] = []
        for index, row in enumerate(dataset):
            if not isinstance(row, Mapping):
                raise ValueError(f"VI-GSM8K row {index} must be a mapping.")
            sample_id = str(row.get("index", index))
            samples.append(
                BenchmarkSample(
                    sample_id=sample_id,
                    question=first_text(row, "question"),
                    options={},
                    answer_key=answer_text(row.get("answer")),
                )
            )
            if limit is not None and len(samples) >= limit:
                break
        return samples
