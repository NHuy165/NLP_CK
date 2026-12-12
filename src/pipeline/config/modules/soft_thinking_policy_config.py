from dataclasses import dataclass


@dataclass(frozen=True)
class SoftThinkingPolicyConfig:
    entropy_threshold: float = 0.01
    min_confident_steps: int = 128

    def __post_init__(self) -> None:
        assert self.entropy_threshold > 0.0
        assert self.min_confident_steps >= 1
