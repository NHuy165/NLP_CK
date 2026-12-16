import csv
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

from src.evaluation.benchmark_summary import BenchmarkSummary
from src.evaluation.sample_result import SampleResult
from src.benchmarks.core.benchmark_sample import BenchmarkSample
from src.pipeline.config.modules.enums import BenchmarkName
from src.pipeline.config.pipeline_config import PipelineConfig

CONFIG_FILENAME = "config.json"
RESULTS_FILENAME = "results.jsonl"
SUMMARY_FILENAME = "summary.json"
SUMMARY_TMP_FILENAME = "summary.json.tmp"


class ResultStore:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.config_path = self.run_dir / CONFIG_FILENAME
        self.results_path = self.run_dir / RESULTS_FILENAME
        self.summary_path = self.run_dir / SUMMARY_FILENAME
        self._summary_tmp_path = self.run_dir / SUMMARY_TMP_FILENAME

    def save_or_validate_config(self, config: PipelineConfig) -> None:
        serialized = self._serialize_config(config)

        if self.config_path.exists():
            existing = json.loads(self.config_path.read_text(encoding="utf-8"))
            for key, default in {
                "benchmark_subset": None,
                "benchmark_split": "test",
                "benchmark_domain": None,
                "benchmark_type": None,
            }.items():
                existing.setdefault(key, default)
            if existing != serialized:
                raise ValueError(
                    f"Config mismatch in existing run directory: {self.run_dir}"
                )
            return

        self.config_path.write_text(
            json.dumps(serialized, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def load_results(self) -> list[SampleResult]:
        if not self.results_path.exists():
            return []

        results: list[SampleResult] = []
        seen_ids: set[str] = set()

        with self.results_path.open("r", encoding="utf-8") as file:
            for line_num, raw_line in enumerate(file, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                record = json.loads(stripped)
                result = SampleResult(**record)
                assert result.sample_id not in seen_ids, (
                    f"Duplicate sample_id {result.sample_id!r} at line {line_num}"
                )
                seen_ids.add(result.sample_id)
                results.append(result)

        return results

    def append_result(self, result: SampleResult) -> None:
        line = json.dumps(asdict(result), ensure_ascii=False)
        with self.results_path.open("a", encoding="utf-8") as file:
            file.write(line + "\n")
            file.flush()
            os.fsync(file.fileno())

    def save_summary(self, summary: BenchmarkSummary) -> None:
        payload = asdict(summary)
        payload.pop("results")

        self._summary_tmp_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(self._summary_tmp_path, self.summary_path)

    def save_submission(
        self,
        benchmark_name: BenchmarkName,
        samples: list[BenchmarkSample],
        results: list[SampleResult],
    ) -> None:
        if benchmark_name not in {BenchmarkName.VBENCH, BenchmarkName.VMLU}:
            return

        for sample in samples:
            self._source_question_id(sample)

        results_by_id = {result.sample_id: result for result in results}
        if benchmark_name == BenchmarkName.VBENCH:
            submission_path = self.run_dir / "submission.jsonl"
            with submission_path.open("w", encoding="utf-8", newline="\n") as file:
                for sample in samples:
                    result = results_by_id[sample.sample_id]
                    record = {
                        "id": self._source_question_id(sample),
                        "answer": result.predicted_answer or "",
                    }
                    file.write(json.dumps(record, ensure_ascii=False) + "\n")
            return

        submission_path = self.run_dir / "submission.csv"
        with submission_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("id", "answer"))
            for sample in samples:
                result = results_by_id[sample.sample_id]
                writer.writerow(
                    (
                        self._source_question_id(sample),
                        result.predicted_answer or "",
                    )
                )

    @staticmethod
    def _source_question_id(sample: BenchmarkSample) -> str | int:
        if sample.submission_id is None:
            raise ValueError(
                f"Sample {sample.sample_id!r} has no source question ID for submission."
            )
        return sample.submission_id

    def _serialize_config(self, config: PipelineConfig) -> dict[str, Any]:
        return json.loads(json.dumps(asdict(config)))
