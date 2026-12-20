import argparse
import copy
import json
import random
import statistics
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from src.evaluation.benchmark_summary import (
    BenchmarkSummary,
    aggregate_benchmark_summary,
)
from src.evaluation.sample_result import SampleResult


@dataclass(frozen=True)
class MetricStatistics:
    mean: float
    std: float


@dataclass(frozen=True)
class MultiRunSummary:
    run_count: int
    metrics: dict[str, MetricStatistics]

    @property
    def accuracy(self) -> MetricStatistics | None:
        return self.metrics.get("accuracy")


def mean_and_std(values: Sequence[float]) -> MetricStatistics:
    if not values:
        raise ValueError("At least one metric value is required.")
    return MetricStatistics(
        mean=statistics.fmean(values),
        std=statistics.stdev(values) if len(values) > 1 else 0.0,
    )


def aggregate_multi_run_summaries(
    summaries: Sequence[BenchmarkSummary],
) -> MultiRunSummary:
    """Aggregate accuracy and benchmark metrics across independent seeds."""
    if not summaries:
        raise ValueError("At least one benchmark run is required.")

    metric_names = {"accuracy"} if any(s.accuracy is not None for s in summaries) else set()
    metric_names.update(name for summary in summaries for name in summary.metrics)
    statistics_by_metric: dict[str, MetricStatistics] = {}
    for name in sorted(metric_names):
        values: list[float] = []
        for summary in summaries:
            value = summary.accuracy if name == "accuracy" else summary.metrics.get(name)
            if value is None:
                raise ValueError(f"Metric {name!r} must be present in every run.")
            values.append(value)
        statistics_by_metric[name] = mean_and_std(values)

    return MultiRunSummary(
        run_count=len(summaries),
        metrics=statistics_by_metric,
    )


# Short public alias for callers that do not need the longer descriptive name.
aggregate_multi_run = aggregate_multi_run_summaries


def load_run_results(run_dir: str | Path) -> list[SampleResult]:
    """Load a manifest-backed results.jsonl file for offline aggregation."""
    directory = Path(run_dir)
    if not (directory / "manifest.json").is_file():
        raise ValueError(
            f"Run directory has no manifest.json and is not a provenance-backed run: {directory}"
        )
    results_path = directory / "results.jsonl"
    if not results_path.is_file():
        raise ValueError(f"Run directory has no results.jsonl: {directory}")
    results: list[SampleResult] = []
    for line_number, line in enumerate(
        results_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not line.strip():
            continue
        try:
            results.append(SampleResult(**json.loads(line)))
        except (json.JSONDecodeError, TypeError, ValueError) as error:
            raise ValueError(
                f"Invalid result at {results_path}:{line_number}: {error}"
            ) from error
    if not results:
        raise ValueError(f"Run directory has no results to aggregate: {directory}")
    return results


def _manifest_experiment_signature(manifest: dict[str, object]) -> dict[str, object]:
    config = manifest.get("config")
    if not isinstance(config, dict):
        raise ValueError("Run manifest has no valid config object.")
    normalized = copy.deepcopy(config)
    generation = normalized.get("generation")
    if isinstance(generation, dict):
        generation.pop("seed", None)
    return {
        "config": normalized,
        "model_revision": manifest.get("model_revision"),
        "dataset_revision": manifest.get("dataset_revision"),
        "prompt_version": manifest.get("prompt_version"),
        "evaluator_version": manifest.get("evaluator_version"),
        "dependency_versions": manifest.get("dependency_versions"),
    }


def summarize_run_directories(run_dirs: Sequence[str | Path]) -> dict[str, object]:
    """Aggregate completed run directories across seeds into JSON-safe output."""
    if not run_dirs:
        raise ValueError("At least one run directory is required.")
    runs: list[dict[str, object]] = []
    summaries: list[BenchmarkSummary] = []
    reference_signature: dict[str, object] | None = None
    reference_sample_ids: set[str] | None = None
    for raw_dir in run_dirs:
        directory = Path(raw_dir)
        manifest = json.loads(
            (directory / "manifest.json").read_text(encoding="utf-8")
        )
        signature = _manifest_experiment_signature(manifest)
        if reference_signature is None:
            reference_signature = signature
        elif signature != reference_signature:
            raise ValueError(
                "Multi-run aggregation requires identical model, benchmark, policy, "
                f"prompt and non-seed configuration; mismatch at {directory}."
            )
        results = load_run_results(directory)
        sample_ids = {result.sample_id for result in results}
        if reference_sample_ids is None:
            reference_sample_ids = sample_ids
        elif sample_ids != reference_sample_ids:
            raise ValueError(
                "Multi-run aggregation requires identical sample IDs across seeds; "
                f"mismatch at {directory}."
            )
        summary = aggregate_benchmark_summary(results)
        summaries.append(summary)
        runs.append(
            {
                "run_dir": str(directory),
                "seed": manifest.get("config", {}).get("generation", {}).get("seed"),
                "config_fingerprint": manifest.get("config_fingerprint"),
                "evaluator_version": manifest.get("evaluator_version"),
                "total_samples": summary.total_samples,
                "scored_samples": summary.scored_samples,
                "accuracy": summary.accuracy,
                "metrics": summary.metrics,
            }
        )
    multi = aggregate_multi_run_summaries(summaries)
    return {
        "run_count": multi.run_count,
        "metrics": {
            name: asdict(statistics_value)
            for name, statistics_value in multi.metrics.items()
        },
        "runs": runs,
    }


__all__ = [
    "MetricStatistics",
    "MultiRunSummary",
    "PairedBootstrapResult",
    "aggregate_multi_run",
    "aggregate_multi_run_summaries",
    "load_run_results",
    "mean_and_std",
    "paired_bootstrap_accuracy",
    "paired_bootstrap_accuracy_difference",
    "summarize_run_directories",
]


@dataclass(frozen=True)
class PairedBootstrapResult:
    observed_difference: float
    ci_lower: float
    ci_upper: float
    sample_count: int
    bootstrap_samples: int
    confidence_level: float
    seed: int

    @property
    def accuracy_difference(self) -> float:
        return self.observed_difference


def _indexed_results(
    run: BenchmarkSummary | Sequence[SampleResult],
) -> dict[str, SampleResult]:
    results = run.results if isinstance(run, BenchmarkSummary) else list(run)
    indexed = {result.sample_id: result for result in results}
    if len(indexed) != len(results):
        raise ValueError("Paired bootstrap requires unique sample IDs within each run.")
    return indexed


def _percentile(sorted_values: Sequence[float], quantile: float) -> float:
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = (len(sorted_values) - 1) * quantile
    lower_index = int(position)
    upper_index = min(lower_index + 1, len(sorted_values) - 1)
    fraction = position - lower_index
    return (
        sorted_values[lower_index] * (1 - fraction)
        + sorted_values[upper_index] * fraction
    )


def paired_bootstrap_accuracy_difference(
    baseline: BenchmarkSummary | Sequence[SampleResult],
    candidate: BenchmarkSummary | Sequence[SampleResult],
    *,
    bootstrap_samples: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 0,
) -> PairedBootstrapResult:
    """Bootstrap paired per-sample correctness differences (candidate-baseline)."""
    if bootstrap_samples <= 0:
        raise ValueError("bootstrap_samples must be positive.")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between zero and one.")

    baseline_results = _indexed_results(baseline)
    candidate_results = _indexed_results(candidate)
    if set(baseline_results) != set(candidate_results):
        raise ValueError("Paired bootstrap requires identical sample IDs in both runs.")

    paired_differences: list[int] = []
    for sample_id in sorted(baseline_results):
        baseline_result = baseline_results[sample_id]
        candidate_result = candidate_results[sample_id]
        if (baseline_result.gold_answer is None) != (candidate_result.gold_answer is None):
            raise ValueError(f"Gold-label availability differs for sample {sample_id!r}.")
        if baseline_result.gold_answer is None:
            continue
        paired_differences.append(
            int(candidate_result.is_correct is True)
            - int(baseline_result.is_correct is True)
        )

    if not paired_differences:
        raise ValueError("Paired bootstrap requires at least one labeled paired sample.")

    observed_difference = statistics.fmean(paired_differences)
    random_generator = random.Random(seed)
    sample_count = len(paired_differences)
    bootstrap_differences = sorted(
        statistics.fmean(
            paired_differences[random_generator.randrange(sample_count)]
            for _ in range(sample_count)
        )
        for _ in range(bootstrap_samples)
    )
    alpha = 1 - confidence_level
    return PairedBootstrapResult(
        observed_difference=observed_difference,
        ci_lower=_percentile(bootstrap_differences, alpha / 2),
        ci_upper=_percentile(bootstrap_differences, 1 - alpha / 2),
        sample_count=sample_count,
        bootstrap_samples=bootstrap_samples,
        confidence_level=confidence_level,
        seed=seed,
    )


paired_bootstrap_accuracy = paired_bootstrap_accuracy_difference


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Summarize multiple manifest-backed run directories."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    summary_parser = subparsers.add_parser("summarize")
    summary_parser.add_argument("--run-dir", action="append", required=True, type=Path)
    summary_parser.add_argument("--output", type=Path, default=None)
    bootstrap_parser = subparsers.add_parser("paired-bootstrap")
    bootstrap_parser.add_argument("--baseline-dir", required=True, type=Path)
    bootstrap_parser.add_argument("--candidate-dir", required=True, type=Path)
    bootstrap_parser.add_argument("--bootstrap-samples", type=int, default=2000)
    bootstrap_parser.add_argument("--confidence-level", type=float, default=0.95)
    bootstrap_parser.add_argument("--seed", type=int, default=0)
    bootstrap_parser.add_argument("--output", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_cli_parser().parse_args(argv)
    if args.command == "summarize":
        payload: object = summarize_run_directories(args.run_dir)
    else:
        payload = asdict(
            paired_bootstrap_accuracy_difference(
                load_run_results(args.baseline_dir),
                load_run_results(args.candidate_dir),
                bootstrap_samples=args.bootstrap_samples,
                confidence_level=args.confidence_level,
                seed=args.seed,
            )
        )
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
