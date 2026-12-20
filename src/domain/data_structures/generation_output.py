from dataclasses import dataclass, field


@dataclass(frozen=True)
class GenerationOutput:
    text: str
    answer_segment: str
    explicit_tokens: int
    explicit_steps: int
    latent_steps: int
    latent_to_explicit_switches: int
    explicit_to_latent_switches: int
    avg_latent_entropy: float
    avg_explicit_entropy: float
    stop_reason: str = "UNKNOWN"
    latent_token_ids: list[int] = field(default_factory=list)
