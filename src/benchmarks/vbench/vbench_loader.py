import json
from collections.abc import Mapping
from pathlib import Path

from src.benchmarks.core.benchmark_loader import (
    BenchmarkLoader,
    BenchmarkSelection,
)
from src.benchmarks.core.benchmark_sample import BenchmarkSample
from src.benchmarks.core.row_utils import first_text, normalize_options


class VBenchLoader(BenchmarkLoader):
    def load(
        self,
        limit: int | None,
        cache_dir: str | None,
        selection: BenchmarkSelection,
    ) -> list[BenchmarkSample]:
        del cache_dir
        if selection.split != "test":
            raise ValueError("VBench currently provides only the public-test split.")
        if selection.question_type == "agent":
            raise ValueError(
                "VBench agent/function-calling questions are not supported by this text-generation pipeline."
            )
        if selection.question_type not in (None, "multiple_choice", "short_answer"):
            raise ValueError(f"Unsupported VBench question type: {selection.question_type}")

        dataset_path = (
            Path(__file__).resolve().parents[3]
            / "dataset"
            / "Vbench"
            / "public-test.jsonl"
        )
        if not dataset_path.is_file():
            raise FileNotFoundError(f"VBench dataset file was not found: {dataset_path}")

        samples: list[BenchmarkSample] = []
        with dataset_path.open("r", encoding="utf-8-sig") as file:
            for line_number, raw_line in enumerate(file, start=1):
                if not raw_line.strip():
                    continue
                row = json.loads(raw_line)
                if not isinstance(row, Mapping):
                    raise ValueError(f"VBench row {line_number} must be a JSON object.")

                domain = str(row.get("domain", ""))
                if selection.domain is not None and domain != selection.domain:
                    continue

                choices = row.get("choices", [])
                function = row.get("function", [])
                if function:
                    continue
                options = normalize_options(choices)
                detected_type = "multiple_choice" if options else "short_answer"
                if (
                    selection.question_type is not None
                    and selection.question_type != detected_type
                ):
                    continue

                original_id = row.get("id")
                if not isinstance(original_id, (str, int)):
                    raise ValueError(f"VBench row {line_number} has an invalid id.")
                samples.append(
                    BenchmarkSample(
                        sample_id=str(original_id),
                        submission_id=original_id,
                        question=first_text(row, "question"),
                        options=options,
                        answer_key=None,
                        domain=domain,
                    )
                )
                if limit is not None and len(samples) >= limit:
                    break

        if not samples:
            raise ValueError(
                "No VBench samples matched the requested domain and question type."
            )
        return samples
