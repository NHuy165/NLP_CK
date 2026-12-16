import json
from collections.abc import Mapping
from pathlib import Path

from src.benchmarks.core.benchmark_loader import (
    BenchmarkLoader,
    BenchmarkSelection,
)
from src.benchmarks.core.benchmark_sample import BenchmarkSample
from src.benchmarks.core.row_utils import answer_text, first_text, flatten_context

_VIHERMES_DATA_URL = (
    "https://raw.githubusercontent.com/ura-hcmut/ViHERMES/main/"
    "dataset/dataset.jsonl"
)


class ViHermesLoader(BenchmarkLoader):
    def load(
        self,
        limit: int | None,
        cache_dir: str | None,
        selection: BenchmarkSelection,
    ) -> list[BenchmarkSample]:
        if selection.split != "test":
            raise ValueError("Vi-HERMES currently exposes its released data as test.")
        dataset_path = (
            Path(__file__).resolve().parents[3]
            / "dataset"
            / "ViHERMES"
            / "dataset.jsonl"
        )
        if dataset_path.is_file():
            rows = self._read_local(dataset_path)
        else:
            rows = self._read_remote(cache_dir)

        samples: list[BenchmarkSample] = []
        for index, row in enumerate(rows):
            samples.append(
                BenchmarkSample(
                    sample_id=f"vihermes_{index}",
                    question=first_text(row, "question"),
                    context=flatten_context(
                        row.get("context_block", row.get("context"))
                    ),
                    options={},
                    answer_key=answer_text(row.get("answer")),
                )
            )
            if limit is not None and len(samples) >= limit:
                break
        return samples

    @staticmethod
    def _read_local(path: Path) -> list[Mapping[str, object]]:
        rows: list[Mapping[str, object]] = []
        with path.open("r", encoding="utf-8-sig") as file:
            for line_number, raw_line in enumerate(file, start=1):
                if not raw_line.strip():
                    continue
                row = json.loads(raw_line)
                if not isinstance(row, Mapping):
                    raise ValueError(
                        f"Vi-HERMES row {line_number} must be a JSON object."
                    )
                rows.append(row)
        return rows

    @staticmethod
    def _read_remote(cache_dir: str | None) -> list[Mapping[str, object]]:
        from datasets import load_dataset

        dataset = load_dataset(
            "json",
            data_files=_VIHERMES_DATA_URL,
            split="train",
            cache_dir=cache_dir,
        )
        return [row for row in dataset if isinstance(row, Mapping)]
