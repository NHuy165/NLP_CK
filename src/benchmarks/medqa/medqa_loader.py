from collections.abc import Mapping

from src.benchmarks.core.benchmark_loader import BenchmarkLoader
from src.benchmarks.core.benchmark_loader import BenchmarkSelection
from src.benchmarks.core.benchmark_sample import BenchmarkSample


class MedQALoader(BenchmarkLoader):
    def load(
        self,
        limit: int | None,
        cache_dir: str | None,
        selection: BenchmarkSelection,
    ) -> list[BenchmarkSample]:
        from datasets import load_dataset

        dataset = load_dataset(
            "GBaker/MedQA-USMLE-4-options",
            split=selection.split,
            cache_dir=cache_dir,
        )

        if limit is not None:
            dataset = dataset.select(range(min(limit, len(dataset))))

        samples: list[BenchmarkSample] = []
        for idx, row in enumerate(dataset):
            assert isinstance(row, Mapping)

            samples.append(
                BenchmarkSample(
                    sample_id=f"medqa_test_{idx}",
                    question=row["question"].strip(),
                    options={
                        k.strip().upper(): v.strip() for k, v in row["options"].items()
                    },
                    answer_key=row["answer_idx"].strip().upper(),
                )
            )

        return samples
