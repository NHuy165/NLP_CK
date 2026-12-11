# src/evaluation/sample_result.py
from dataclasses import dataclass


@dataclass(frozen=True)
class SampleResult:
    sample_id: str
    gold_answer: str
    predicted_answer: str | None
    is_correct: bool
    explicit_tokens: int
    latent_steps: int
    latent_to_explicit_switches: int
    explicit_to_latent_switches: int
    avg_latent_entropy: float
    avg_explicit_entropy: float
    elapsed_seconds: float
    generated_text: str
