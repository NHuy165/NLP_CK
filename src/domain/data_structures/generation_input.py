from dataclasses import dataclass


@dataclass
class GenerationInput:
    prompt: str
    max_steps: int  # Thường là 32768
    temperature: float
    max_candidate_tokens: int
    cumulative_prob_threshold: float
    min_p: float = 0.0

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
