from dataclasses import dataclass

from src.evaluation.sample_result import SampleResult


@dataclass(frozen=True)
class BenchmarkSummary:
    total_samples: int
    scored_samples: int
    correct_count: int
    unparsed_count: int
    accuracy: float
    avg_explicit_tokens: float
    avg_explicit_steps: float
    avg_latent_steps: float
    avg_latent_to_explicit_switches: float
    avg_explicit_to_latent_switches: float
    avg_latent_entropy: float
    avg_explicit_entropy: float
    avg_elapsed_seconds: float
    results: list[SampleResult]


def aggregate_benchmark_summary(results: list[SampleResult]) -> BenchmarkSummary:
    assert len(results) >= 1

    total_samples = len(results)
    scored_samples = sum(1 for r in results if r.gold_answer is not None)
    correct_count = sum(1 for r in results if r.is_correct is True)
    unparsed_count = sum(1 for r in results if r.predicted_answer is None)

    return BenchmarkSummary(
        total_samples=total_samples,
        scored_samples=scored_samples,
        correct_count=correct_count,
        unparsed_count=unparsed_count,
        accuracy=correct_count / scored_samples if scored_samples else 0.0,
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
    )
