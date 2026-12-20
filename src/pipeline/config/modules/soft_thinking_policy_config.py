from dataclasses import dataclass


@dataclass(frozen=True)
class SoftThinkingPolicyConfig:
    entropy_threshold: float = 0.01
    min_confident_steps: int = 128

    def __post_init__(self) -> None:
        if self.entropy_threshold <= 0.0:
            raise ValueError("Soft-thinking entropy_threshold must be positive.")
        if self.min_confident_steps < 1:
            raise ValueError("min_confident_steps must be at least 1.")
