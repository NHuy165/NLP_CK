from dataclasses import dataclass


@dataclass(frozen=True)
class GenerationConfig:
    max_steps: int = 32768
    temperature: float = 0.6
    max_candidate_tokens: int = 20
    cumulative_prob_threshold: float = 0.95
    min_p: float = 0.0
    seed: int = 42
    deterministic: bool = True

    def __post_init__(self) -> None:
        if self.max_steps < 1:
            raise ValueError("max_steps must be at least 1.")
        if self.temperature < 0.0:
            raise ValueError("temperature must be non-negative.")
        if self.max_candidate_tokens < 1:
            raise ValueError("max_candidate_tokens must be at least 1.")
        if not 0.0 < self.cumulative_prob_threshold <= 1.0:
            raise ValueError("cumulative_prob_threshold must be in (0, 1].")
        if not 0.0 <= self.min_p <= 1.0:
            raise ValueError("min_p must be in [0, 1].")
        if self.seed < 0:
            raise ValueError("seed must be non-negative.")
