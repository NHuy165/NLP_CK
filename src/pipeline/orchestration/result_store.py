import csv
import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any
from collections.abc import Mapping, Sequence

from src.evaluation.benchmark_summary import BenchmarkSummary
from src.evaluation.sample_result import SampleResult
from src.benchmarks.core.benchmark_sample import BenchmarkSample
from src.pipeline.config.modules.enums import BenchmarkName
from src.pipeline.config.pipeline_config import PipelineConfig
from src.pipeline.orchestration.manifest import MANIFEST_FILENAME, serialize_config

CONFIG_FILENAME = "config.json"
RESULTS_FILENAME = "results.jsonl"
SUMMARY_FILENAME = "summary.json"
SUMMARY_TMP_FILENAME = "summary.json.tmp"


class ResultStore:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.config_path = self.run_dir / CONFIG_FILENAME
        self.manifest_path = self.run_dir / MANIFEST_FILENAME
        self.results_path = self.run_dir / RESULTS_FILENAME
        self.summary_path = self.run_dir / SUMMARY_FILENAME
        self._summary_tmp_path = self.run_dir / SUMMARY_TMP_FILENAME

    def has_run_artifacts(self) -> bool:
        return any(self.run_dir.iterdir())

    def save_or_validate_config(self, config: PipelineConfig) -> None:
        """Legacy config compatibility helper; manifests authorize actual resumes."""
        serialized = self._serialize_config(config)

        if self.config_path.exists():
            try:
                existing = json.loads(self.config_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as error:
                raise ValueError(
                    f"Config file is malformed in run directory: {self.config_path}"
                ) from error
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

        self._atomic_write_text(
            self.config_path,
            json.dumps(serialized, indent=2, ensure_ascii=False) + "\n",
        )

    def load_manifest(self) -> dict[str, Any]:
        try:
            payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise ValueError(
                f"Run manifest is malformed: {self.manifest_path}. Refusing to "
                "resume; repair it from a trusted backup or use a new run directory."
            ) from error
        if not isinstance(payload, dict):
            raise ValueError(
                f"Run manifest must contain a JSON object: {self.manifest_path}"
            )
        return payload

    def save_manifest(self, manifest: Mapping[str, Any]) -> None:
        self._atomic_write_json(self.manifest_path, manifest)

    def load_results(self) -> list[SampleResult]:
        if not self.results_path.exists():
            return []

        raw_bytes = self.results_path.read_bytes()
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError(
                f"Results file is not valid UTF-8 at byte {error.start}: "
                f"{self.results_path}. No data was changed; restore or repair the "
                "file before resuming."
            ) from error

        results: list[SampleResult] = []
        seen_ids: set[str] = set()
        lines = text.splitlines(keepends=True)
        for line_num, raw_line in enumerate(lines, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            is_unterminated_final_line = (
                line_num == len(lines)
                and not raw_line.endswith(("\n", "\r"))
            )
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as error:
                if is_unterminated_final_line:
                    message = (
                        "Partial final JSONL record detected at line "
                        f"{line_num} in {self.results_path}. The previous process "
                        "may have been interrupted while appending."
                    )
                else:
                    message = (
                        f"Malformed JSONL record at line {line_num} in "
                        f"{self.results_path}."
                    )
                raise ValueError(
                    message
                    + " No results were deleted or overwritten. Inspect and repair "
                    "that record manually (or restore results.jsonl from backup), "
                    "then retry; alternatively use a new run directory."
                ) from error

            if not isinstance(record, dict):
                record_kind = (
                    "Partial final JSONL record detected"
                    if is_unterminated_final_line
                    else "Invalid JSONL record"
                )
                raise ValueError(
                    f"{record_kind} at line {line_num} in {self.results_path}: "
                    "the value must be an object. No data was changed; repair the "
                    "file or restore it from backup before resuming."
                )
            try:
                result = SampleResult(**record)
            except (TypeError, ValueError) as error:
                record_kind = (
                    "Partial final JSONL record detected"
                    if is_unterminated_final_line
                    else "Invalid sample result"
                )
                raise ValueError(
                    f"{record_kind} at line {line_num} in {self.results_path}: "
                    f"{error}. No data was changed; repair the record or restore "
                    "it from backup before resuming."
                ) from error
            if result.sample_id in seen_ids:
                raise ValueError(
                    f"Duplicate sample_id {result.sample_id!r} at line {line_num} "
                    f"in {self.results_path}. No data was changed; resolve the "
                    "duplicate explicitly before resuming."
                )
            seen_ids.add(result.sample_id)
            results.append(result)

        return results

    def append_result(self, result: SampleResult) -> None:
        line = json.dumps(asdict(result), ensure_ascii=False).encode("utf-8")
        prefix = self._append_prefix_after_validating_final_record()
        with self.results_path.open("ab") as file:
            if prefix:
                file.write(prefix)
            file.write(line + b"\n")
            file.flush()
            os.fsync(file.fileno())

    def replace_results(self, results: Sequence[SampleResult]) -> None:
        """Atomically replace results, used only after every re-score succeeds."""
        serialized = "".join(
            json.dumps(asdict(result), ensure_ascii=False) + "\n"
            for result in results
        )
        self._atomic_write_text(self.results_path, serialized)

    def save_summary(
        self,
        summary: BenchmarkSummary,
        selection: Mapping[str, Any] | None = None,
    ) -> None:
        payload = asdict(summary)
        payload.pop("results")
        if selection is not None:
            payload["selection"] = dict(selection)
        self._atomic_write_json(self.summary_path, payload)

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
            from src.benchmarks.vbench.vbench_loader import VBenchLoader

            submission_path = self.run_dir / VBenchLoader.submission_name
            with submission_path.open("w", encoding="utf-8", newline="\n") as file:
                for sample in samples:
                    result = results_by_id[sample.sample_id]
                    record = {
                        "id": self._source_question_id(sample),
                        "answer": result.predicted_answer or "",
                    }
                    file.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._atomic_write_json(
                self.run_dir / "submission_metadata.json",
                {
                    **VBenchLoader.submission_metadata,
                    "submission_file": submission_path.name,
                    "generated_rows": len(samples),
                },
            )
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

    def _append_prefix_after_validating_final_record(self) -> bytes:
        if not self.results_path.exists() or self.results_path.stat().st_size == 0:
            return b""
        with self.results_path.open("rb") as file:
            file.seek(-1, os.SEEK_END)
            final_byte = file.read(1)
        if final_byte in {b"\n", b"\r"}:
            return b""

        final_line = self.results_path.read_bytes().splitlines()[-1]
        try:
            record = json.loads(final_line.decode("utf-8"))
            if not isinstance(record, dict):
                raise TypeError("the final record is not a JSON object")
            SampleResult(**record)
        except (json.JSONDecodeError, UnicodeDecodeError, TypeError, ValueError) as error:
            raise ValueError(
                f"Partial final JSONL record detected in {self.results_path}; "
                "refusing to append. No data was changed. Repair the final record "
                "manually or restore the file from backup before retrying."
            ) from error
        return b"\n"

    def _atomic_write_json(self, path: Path, payload: Mapping[str, Any]) -> None:
        self._atomic_write_text(
            path,
            json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        )

    def _atomic_write_text(self, path: Path, contents: str) -> None:
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=self.run_dir,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as file:
                temporary_path = Path(file.name)
                file.write(contents)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary_path, path)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()

    @staticmethod
    def _source_question_id(sample: BenchmarkSample) -> str | int:
        if sample.submission_id is None:
            raise ValueError(
                f"Sample {sample.sample_id!r} has no source question ID for submission."
            )
        return sample.submission_id

    def _serialize_config(self, config: PipelineConfig) -> dict[str, Any]:
        return serialize_config(config)
