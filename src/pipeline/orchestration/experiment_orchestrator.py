import logging
from pathlib import Path
from typing import Any
from collections.abc import Mapping, Sequence

from src.benchmarks.core.benchmark_loader import BenchmarkSelection
from src.benchmarks.core.benchmark_sample import BenchmarkSample
from src.evaluation.benchmark_summary import (
    BenchmarkSummary,
    aggregate_benchmark_summary,
)
from src.evaluation.rescore import rescore_sample_result
from src.evaluation.sample_result import SampleResult
from src.pipeline.config.pipeline_config import PipelineConfig
from src.pipeline.factories.benchmark_factory import (
    build_answer_extractor,
    build_benchmark_runner,
    build_prompt_formatter,
)
from src.pipeline.factories.engine_factory import build_inference_engine
from src.pipeline.orchestration.benchmark_cache import BenchmarkCache
from src.pipeline.orchestration.manifest import (
    build_run_manifest,
    preserve_generation_provenance,
    validate_common_prefix,
    validate_input_hashes,
    validate_manifest_compatibility,
)
from src.pipeline.orchestration.model_cache import ModelCache
from src.pipeline.orchestration.result_store import ResultStore

logger = logging.getLogger(__name__)

_GENERATION_FIELDS = (
    "generated_text",
    "stop_reason",
    "explicit_tokens",
    "explicit_steps",
    "latent_steps",
    "latent_to_explicit_switches",
    "explicit_to_latent_switches",
    "avg_latent_entropy",
    "avg_explicit_entropy",
    "elapsed_seconds",
)


class ExperimentOrchestrator:
    def __init__(
        self,
        model_cache: ModelCache,
        benchmark_cache: BenchmarkCache,
    ) -> None:
        self.model_cache = model_cache
        self.benchmark_cache = benchmark_cache

    def run(
        self,
        config: PipelineConfig,
        run_dir: Path,
        limit: int | None,
        rescore_only: bool = False,
    ) -> BenchmarkSummary:
        if limit is not None and limit <= 0:
            raise ValueError("limit must be at least 1 when provided.")

        store = ResultStore(run_dir)
        existing_manifest = (
            store.load_manifest() if store.manifest_path.exists() else None
        )
        if existing_manifest is None:
            if store.has_run_artifacts():
                raise ValueError(
                    f"Legacy or uninitialized run at {run_dir} has no "
                    f"{store.manifest_path.name}. Refusing to resume because config, "
                    "code, evaluator, and per-sample inputs cannot be verified. "
                    "Use a new run directory; existing files were not changed."
                )
            if rescore_only:
                raise ValueError(
                    "rescore_only requires an existing manifest and generated "
                    "results; no model was loaded and no files were created."
                )

        selection = BenchmarkSelection(
            split=config.benchmark_split,
            subset=config.benchmark_subset,
            domain=config.benchmark_domain,
            question_type=config.benchmark_type,
        )
        # The cache always loads the full selection. Keeping the full ordered list
        # lets us validate every stored prefix, including results outside a newly
        # shrunk summary scope.
        all_samples = self.benchmark_cache.get_samples(
            benchmark_name=config.benchmark_name,
            limit=None,
            selection=selection,
        )
        self._validate_unique_sample_ids(all_samples)
        samples = list(all_samples if limit is None else all_samples[:limit])
        if not samples:
            raise ValueError("Benchmark selection produced no samples to evaluate.")

        existing_results = store.load_results()
        result_samples = self._validate_result_prefix(existing_results, all_samples)
        prompt_formatter = build_prompt_formatter(
            config.benchmark_name,
            prompt_mode=config.prompt_mode,
            policy_name=config.policy_name,
        )
        revision_getter = getattr(self.benchmark_cache, "get_dataset_revision", None)
        dataset_revision = (
            revision_getter(config.benchmark_name, selection)
            if callable(revision_getter)
            else None
        )
        current_manifest = build_run_manifest(
            config=config,
            limit=limit,
            samples=samples,
            prompt_formatter=prompt_formatter,
            dataset_revision=dataset_revision,
        )

        manifest_to_save = current_manifest
        if existing_manifest is not None:
            validate_manifest_compatibility(
                existing_manifest,
                current_manifest,
                rescore_only=rescore_only,
            )
            validate_common_prefix(
                existing_manifest,
                [sample.sample_id for sample in samples],
            )
            stored_hashes = existing_manifest.get("input_hashes")
            if not isinstance(stored_hashes, Mapping):
                raise ValueError(
                    "Manifest input_hashes are missing or malformed; refusing to "
                    "resume. Use a new run directory."
                )
            missing_hash_ids = [
                result.sample_id
                for result in existing_results
                if result.sample_id not in stored_hashes
            ]
            if missing_hash_ids:
                raise ValueError(
                    "Manifest lacks input hashes for stored results: "
                    + ", ".join(repr(sample_id) for sample_id in missing_hash_ids)
                    + ". Refusing to resume; use a new run directory."
                )

            relevant_samples = self._deduplicate_samples(
                [*samples, *result_samples]
            )
            current_manifest["input_hashes"] = validate_input_hashes(
                existing_manifest,
                relevant_samples,
                prompt_formatter,
            )
            current_timestamp = current_manifest["created_at"]
            current_manifest["created_at"] = existing_manifest.get(
                "created_at", current_timestamp
            )
            current_manifest["updated_at"] = current_timestamp
            if "last_rescore" in existing_manifest:
                current_manifest["last_rescore"] = existing_manifest["last_rescore"]
            if rescore_only:
                manifest_to_save = preserve_generation_provenance(
                    existing_manifest,
                    current_manifest,
                )

        # config.json remains a convenient, backward-compatible snapshot. The
        # signed-by-content manifest above, not this legacy file, authorizes resume.
        store.save_or_validate_config(config)

        if rescore_only:
            # Validate the requested scope before replacing any stored records.
            self._scoped_results(samples, existing_results)
            all_results = self._rescore_results(
                store=store,
                config=config,
                results=existing_results,
                result_samples=result_samples,
            )
            # Replace data before updating evaluator metadata. A crash between the
            # two atomic writes therefore causes another safe re-score, never a
            # claim that old correctness values came from the new evaluator.
            store.save_manifest(manifest_to_save)
        else:
            # Persist hashes before generation so an interrupted process can be
            # validated and resumed without trusting a legacy results-only run.
            store.save_manifest(manifest_to_save)
            self._generate_remaining(
                config=config,
                store=store,
                samples=samples,
                existing_results=existing_results,
            )
            all_results = store.load_results()

        scoped_results = self._scoped_results(samples, all_results)
        summary = aggregate_benchmark_summary(scoped_results)
        store.save_submission(config.benchmark_name, samples, scoped_results)
        # Always write the current scope, even when older results outside that
        # scope remain in results.jsonl after a limit shrink.
        store.save_summary(summary, selection=manifest_to_save["selection"])

        accuracy_for_log = (
            "n/a" if summary.accuracy is None else f"{summary.accuracy:.4f}"
        )
        logger.info(
            "Finished %s%s: accuracy=%s (%d/%d scored, %d total), unparsed=%d",
            run_dir.name,
            " [re-score only]" if rescore_only else "",
            accuracy_for_log,
            summary.correct_count,
            summary.scored_samples,
            summary.total_samples,
            summary.unparsed_count,
        )
        return summary

    def rescore(
        self,
        config: PipelineConfig,
        run_dir: Path,
        limit: int | None,
    ) -> BenchmarkSummary:
        return self.run(config, run_dir, limit, rescore_only=True)

    def _generate_remaining(
        self,
        config: PipelineConfig,
        store: ResultStore,
        samples: list[BenchmarkSample],
        existing_results: list[SampleResult],
    ) -> None:
        completed_ids = {result.sample_id for result in existing_results}
        remaining_samples = [
            sample for sample in samples if sample.sample_id not in completed_ids
        ]
        total_count = len(samples)
        already_done_count = total_count - len(remaining_samples)
        logger.info(
            "Run %s: %d/%d samples already completed, %d remaining.",
            store.run_dir.name,
            already_done_count,
            total_count,
            len(remaining_samples),
        )
        if not remaining_samples:
            return

        model, data_ops = self.model_cache.get_or_load(config.model)
        engine = build_inference_engine(
            model=model,
            data_ops=data_ops,
            config=config,
        )
        runner = build_benchmark_runner(engine=engine, config=config)
        completed_counter = already_done_count

        def handle_sample_completed(result: SampleResult) -> None:
            nonlocal completed_counter
            store.append_result(result)
            completed_counter += 1
            logger.info(
                "[%d/%d] id=%s pred=%s gold=%s correct=%s time=%.2fs",
                completed_counter,
                total_count,
                result.sample_id,
                result.predicted_answer,
                result.gold_answer,
                result.is_correct,
                result.elapsed_seconds,
            )

        runner.run(
            samples=remaining_samples,
            on_sample_completed=handle_sample_completed,
        )

    def _rescore_results(
        self,
        store: ResultStore,
        config: PipelineConfig,
        results: list[SampleResult],
        result_samples: list[BenchmarkSample],
    ) -> list[SampleResult]:
        if not results:
            raise ValueError(
                "rescore_only found no generated results to re-score. Run normal "
                "generation first; no model was loaded."
            )
        if len(results) != len(result_samples):
            raise ValueError(
                "Internal input/result alignment mismatch; refusing to re-score."
            )

        extractor = build_answer_extractor(
            config.benchmark_name,
            think_end_text=config.model.think_end_text,
        )
        rescored_results = [
            self._rescore_one(result, sample, extractor)
            for result, sample in zip(results, result_samples, strict=True)
        ]
        store.replace_results(rescored_results)
        logger.info(
            "Atomically re-scored %d stored results in %s without loading a model.",
            len(rescored_results),
            store.run_dir,
        )
        return rescored_results

    @staticmethod
    def _rescore_one(
        result: SampleResult,
        sample: BenchmarkSample,
        extractor: Any,
    ) -> SampleResult:
        rescored = rescore_sample_result(result, sample, extractor)
        if not isinstance(rescored, SampleResult):
            raise TypeError("rescore_sample_result must return a SampleResult.")
        if rescored.sample_id != result.sample_id:
            raise ValueError("Re-scoring changed sample_id; refusing to save results.")
        for field_name in _GENERATION_FIELDS:
            if hasattr(result, field_name) and getattr(rescored, field_name) != getattr(
                result, field_name
            ):
                raise ValueError(
                    f"Re-scoring changed generation field {field_name!r}; "
                    "refusing to save results."
                )
        return rescored

    @staticmethod
    def _validate_result_prefix(
        results: Sequence[SampleResult],
        all_samples: Sequence[BenchmarkSample],
    ) -> list[BenchmarkSample]:
        if len(results) > len(all_samples):
            raise ValueError(
                "Stored results are longer than the current benchmark selection; "
                "data/order may have changed. Refusing to reuse them."
            )

        aligned_samples: list[BenchmarkSample] = []
        for index, result in enumerate(results):
            sample = all_samples[index]
            if result.sample_id != sample.sample_id:
                raise ValueError(
                    "Stored results are not an ordered prefix of the current "
                    f"benchmark selection at position {index}: expected "
                    f"{sample.sample_id!r}, found {result.sample_id!r}. Refusing "
                    "to reuse generation/correctness; use a new run directory."
                )
            expected_gold = (
                sample.answer_key.strip()
                if sample.answer_key is not None
                else None
            )
            if result.gold_answer != expected_gold:
                raise ValueError(
                    f"Stored gold answer for sample {sample.sample_id!r} does not "
                    "match the validated dataset input. Refusing to reuse stale "
                    "correctness; restore consistent results or use a new run directory."
                )
            aligned_samples.append(sample)
        return aligned_samples

    @staticmethod
    def _scoped_results(
        samples: Sequence[BenchmarkSample],
        all_results: Sequence[SampleResult],
    ) -> list[SampleResult]:
        results_by_id = {result.sample_id: result for result in all_results}
        missing_ids = [
            sample.sample_id
            for sample in samples
            if sample.sample_id not in results_by_id
        ]
        if missing_ids:
            raise ValueError(
                "Current scope is missing generated results for: "
                + ", ".join(repr(sample_id) for sample_id in missing_ids)
                + ". Run normal generation to complete them; re-scoring cannot "
                "create missing generations."
            )
        return [results_by_id[sample.sample_id] for sample in samples]

    @staticmethod
    def _validate_unique_sample_ids(samples: Sequence[BenchmarkSample]) -> None:
        sample_ids = [sample.sample_id for sample in samples]
        if len(sample_ids) != len(set(sample_ids)):
            raise ValueError("Benchmark selection contains duplicate sample IDs.")

    @staticmethod
    def _deduplicate_samples(
        samples: Sequence[BenchmarkSample],
    ) -> list[BenchmarkSample]:
        by_id = {sample.sample_id: sample for sample in samples}
        return list(by_id.values())
