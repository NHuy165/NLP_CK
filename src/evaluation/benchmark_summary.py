# src/evaluation/benchmark_summary.py
from dataclasses import dataclass

from src.evaluation.sample_result import SampleResult


@dataclass(frozen=True)
class BenchmarkSummary:
    total_samples: int
    correct_count: int
    unparsed_count: int
    accuracy: float
    avg_explicit_tokens: float
    avg_latent_steps: float
    avg_latent_to_explicit_switches: float
    avg_explicit_to_latent_switches: float
    avg_latent_entropy: float
    avg_explicit_entropy: float
    avg_elapsed_seconds: float
    results: list[SampleResult]
