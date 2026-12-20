from collections.abc import Mapping

from src.benchmarks.core.benchmark_loader import BenchmarkLoader
from src.benchmarks.core.benchmark_loader import BenchmarkSelection
from src.benchmarks.core.benchmark_sample import BenchmarkSample


class MedQALoader(BenchmarkLoader):
    # Resolved from https://huggingface.co/api/datasets/GBaker/MedQA-USMLE-4-options.
    dataset_id = "GBaker/MedQA-USMLE-4-options"
    dataset_revision = "0fb93dd23a7339b6dcd27e241cb9b5eca62d4d18"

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
            revision=self.dataset_revision,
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
