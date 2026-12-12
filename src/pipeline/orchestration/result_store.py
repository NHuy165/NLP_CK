import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

from src.evaluation.benchmark_summary import BenchmarkSummary
from src.evaluation.sample_result import SampleResult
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

    def _serialize_config(self, config: PipelineConfig) -> dict[str, Any]:
        return json.loads(json.dumps(asdict(config)))
