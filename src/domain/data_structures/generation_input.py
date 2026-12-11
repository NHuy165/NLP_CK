from dataclasses import dataclass


@dataclass
class GenerationInput:
    prompt: str
    max_steps: int  # Thường là 32768
    temperature: float
    max_candidate_tokens: int
    cumulative_prob_threshold: float

    def __post_init__(self) -> None:
        assert self.max_steps >= 1
        assert self.temperature >= 0.0
        assert self.max_candidate_tokens >= 1
        assert 0.0 < self.cumulative_prob_threshold <= 1.0
