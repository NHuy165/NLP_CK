from collections.abc import Mapping

from datasets import load_dataset

from src.benchmarks.core.benchmark_loader import BenchmarkLoader
from src.benchmarks.core.benchmark_sample import BenchmarkSample


class MedQALoader(BenchmarkLoader):
    def load(self, limit: int | None = None) -> list[BenchmarkSample]:
        dataset = load_dataset(
            "GBaker/MedQA-USMLE-4-options",
            split="test",
        )

        if limit is not None:
            dataset = dataset.select(range(min(limit, len(dataset))))

        samples: list[BenchmarkSample] = []
        for idx, row in enumerate(dataset):
            assert isinstance(row, Mapping)

            samples.append(
                BenchmarkSample(
                    sample_id=f"medqa_{'test'}_{idx}",
                    question=row["question"].strip(),
                    options={
                        k.strip().upper(): v.strip() for k, v in row["options"].items()
                    },
                    answer_key=row["answer_idx"].strip().upper(),
                )
            )

        return samples
