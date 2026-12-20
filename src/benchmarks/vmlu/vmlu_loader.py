import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

from src.benchmarks.core.benchmark_loader import (
    BenchmarkLoader,
    BenchmarkSelection,
)
from src.benchmarks.core.benchmark_sample import BenchmarkSample
from src.benchmarks.core.row_utils import first_text, normalize_options


class VMLULoader(BenchmarkLoader):
    dataset_id = "VMLU/vmlu_mqa_v1.5"
    dataset_revision = "release-v1.5"

    def load(
        self,
        limit: int | None,
        cache_dir: str | None,
        selection: BenchmarkSelection,
    ) -> list[BenchmarkSample]:
        del cache_dir
        dataset_path = (
            Path(__file__).resolve().parents[3]
            / "dataset"
            / "VMLU"
            / "vmlu_mqa_v1.5"
            / f"{selection.split}.jsonl"
        )
        if not dataset_path.is_file():
            raise FileNotFoundError(
                f"VMLU split {selection.split!r} was not found: {dataset_path}"
            )
        self.dataset_id = f"VMLU/vmlu_mqa_v1.5/{selection.split}.jsonl"
        self.dataset_revision = "sha256:" + hashlib.sha256(
            dataset_path.read_bytes()
        ).hexdigest()

        samples: list[BenchmarkSample] = []
        with dataset_path.open("r", encoding="utf-8-sig") as file:
            for line_number, raw_line in enumerate(file, start=1):
                if not raw_line.strip():
                    continue
                row = json.loads(raw_line)
                if not isinstance(row, Mapping):
                    raise ValueError(f"VMLU row {line_number} must be a JSON object.")
                original_id = row.get("id")
                if not isinstance(original_id, (str, int)):
                    raise ValueError(f"VMLU row {line_number} has an invalid id.")
                samples.append(
                    BenchmarkSample(
                        sample_id=str(original_id),
                        submission_id=original_id,
                        question=first_text(row, "question"),
                        options=normalize_options(row.get("choices", [])),
                        answer_key=(
                            str(row["answer"]).strip().upper()
                            if row.get("answer") is not None
                            else None
                        ),
                    )
                )
                if limit is not None and len(samples) >= limit:
                    break
        return samples
