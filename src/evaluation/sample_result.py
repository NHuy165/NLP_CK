from dataclasses import dataclass, field


@dataclass(frozen=True)
class SampleResult:
    sample_id: str
    gold_answer: str | None
    predicted_answer: str | None
    is_correct: bool | None
    explicit_tokens: int
    explicit_steps: int
    latent_steps: int
    latent_to_explicit_switches: int
    explicit_to_latent_switches: int
    avg_latent_entropy: float
    avg_explicit_entropy: float
    elapsed_seconds: float
    generated_text: str
    metric_scores: dict[str, float] = field(default_factory=dict)
    answer_segment: str = ""
    stop_reason: str = "UNKNOWN"
