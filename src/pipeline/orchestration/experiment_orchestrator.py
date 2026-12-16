import logging
from pathlib import Path

from src.benchmarks.core.benchmark_loader import BenchmarkSelection
from src.evaluation.benchmark_summary import (
    BenchmarkSummary,
    aggregate_benchmark_summary,
)
from src.evaluation.sample_result import SampleResult
from src.pipeline.config.pipeline_config import PipelineConfig
from src.pipeline.factories.benchmark_factory import build_benchmark_runner
from src.pipeline.factories.engine_factory import build_inference_engine
from src.pipeline.orchestration.benchmark_cache import BenchmarkCache
from src.pipeline.orchestration.model_cache import ModelCache
from src.pipeline.orchestration.result_store import ResultStore

logger = logging.getLogger(__name__)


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
    ) -> BenchmarkSummary:
        store = ResultStore(run_dir)
        store.save_or_validate_config(config)

        samples = self.benchmark_cache.get_samples(
            benchmark_name=config.benchmark_name,
            limit=limit,
            selection=BenchmarkSelection(
                split=config.benchmark_split,
                subset=config.benchmark_subset,
                domain=config.benchmark_domain,
                question_type=config.benchmark_type,
            ),
        )
        assert len(samples) >= 1

        existing_results = store.load_results()
        completed_ids = {result.sample_id for result in existing_results}
        remaining_samples = [
            sample for sample in samples if sample.sample_id not in completed_ids
        ]

        total_count = len(samples)
        already_done_count = total_count - len(remaining_samples)
        logger.info(
            "Run %s: %d/%d samples already completed, %d remaining.",
            run_dir.name,
            already_done_count,
            total_count,
            len(remaining_samples),
        )

        if remaining_samples:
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

        all_results = store.load_results()
        results_by_id = {result.sample_id: result for result in all_results}
        scoped_results = [results_by_id[sample.sample_id] for sample in samples]
        summary = aggregate_benchmark_summary(scoped_results)
        store.save_submission(config.benchmark_name, samples, scoped_results)

        if len(all_results) == len(scoped_results):
            store.save_summary(summary)
        else:
            logger.warning(
                "Run %s: store has %d samples but current run is scoped to %d; skipping summary.json overwrite.",
                run_dir.name,
                len(all_results),
                len(scoped_results),
            )

        logger.info(
            "Finished %s: accuracy=%.4f (%d/%d scored, %d total), unparsed=%d",
            run_dir.name,
            summary.accuracy,
            summary.correct_count,
            summary.scored_samples,
            summary.total_samples,
            summary.unparsed_count,
        )
        return summary
