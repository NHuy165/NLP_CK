import math
from dataclasses import dataclass, field

from src.evaluation.sample_result import SampleResult


@dataclass(frozen=True)
class BenchmarkSummary:
    total_samples: int
    scored_samples: int
    correct_count: int
    unparsed_count: int
    accuracy: float | None
    avg_explicit_tokens: float
    avg_explicit_steps: float
    avg_latent_steps: float
    avg_latent_to_explicit_switches: float
    avg_explicit_to_latent_switches: float
    avg_latent_entropy: float
    avg_explicit_entropy: float
    avg_elapsed_seconds: float
    results: list[SampleResult]
    metrics: dict[str, float] = field(default_factory=dict)
    accuracy_ci: tuple[float, float] | None = None

    @property
    def accuracy_ci_95(self) -> tuple[float, float] | None:
        return self.accuracy_ci


def wilson_score_interval(
    correct_count: int,
    sample_count: int,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    if sample_count <= 0:
        raise ValueError("Wilson interval requires at least one scored sample.")
    if not 0 <= correct_count <= sample_count:
        raise ValueError("correct_count must be between zero and sample_count.")
    if z <= 0:
        raise ValueError("z must be positive.")

    proportion = correct_count / sample_count
    z_squared = z * z
    denominator = 1 + z_squared / sample_count
    center = (proportion + z_squared / (2 * sample_count)) / denominator
    margin = (
        z
        * math.sqrt(
            proportion * (1 - proportion) / sample_count
            + z_squared / (4 * sample_count * sample_count)
        )
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def aggregate_benchmark_summary(results: list[SampleResult]) -> BenchmarkSummary:
    assert len(results) >= 1

    total_samples = len(results)
    scored_results = [result for result in results if result.gold_answer is not None]
    scored_samples = len(scored_results)
    correct_count = sum(1 for result in scored_results if result.is_correct is True)
    unparsed_count = sum(1 for result in results if result.predicted_answer is None)
    accuracy = correct_count / scored_samples if scored_samples else None

    metric_names = sorted(
        {
            name
            for result in scored_results
            for name in result.metric_scores
        }
    )
    metrics = {
        name: sum(
            result.metric_scores[name]
            for result in scored_results
            if name in result.metric_scores
        )
        / sum(1 for result in scored_results if name in result.metric_scores)
        for name in metric_names
    }

    return BenchmarkSummary(
        total_samples=total_samples,
        scored_samples=scored_samples,
        correct_count=correct_count,
        unparsed_count=unparsed_count,
        accuracy=accuracy,
        avg_explicit_tokens=sum(r.explicit_tokens for r in results) / total_samples,
        avg_explicit_steps=sum(r.explicit_steps for r in results) / total_samples,
        avg_latent_steps=sum(r.latent_steps for r in results) / total_samples,
        avg_latent_to_explicit_switches=sum(
            r.latent_to_explicit_switches for r in results
        )
        / total_samples,
        avg_explicit_to_latent_switches=sum(
            r.explicit_to_latent_switches for r in results
        )
        / total_samples,
        avg_latent_entropy=sum(r.avg_latent_entropy for r in results) / total_samples,
        avg_explicit_entropy=sum(r.avg_explicit_entropy for r in results)
        / total_samples,
        avg_elapsed_seconds=sum(r.elapsed_seconds for r in results) / total_samples,
        results=results,
        metrics=metrics,
        accuracy_ci=(
            wilson_score_interval(correct_count, scored_samples)
            if scored_samples
            else None
        ),
    )
