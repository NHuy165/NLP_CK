from dataclasses import dataclass


@dataclass(frozen=True)
class GenerationConfig:
    max_steps: int = 32768
    temperature: float = 0.6
    max_candidate_tokens: int = 20
    cumulative_prob_threshold: float = 0.95
    seed: int = 42

    def __post_init__(self) -> None:
        assert self.max_steps >= 1
        assert self.temperature >= 0.0
        assert self.max_candidate_tokens >= 1
        assert 0.0 < self.cumulative_prob_threshold <= 1.0
        assert self.seed >= 0
