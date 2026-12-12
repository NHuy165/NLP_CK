from dataclasses import dataclass


@dataclass(frozen=True)
class SeLaRPolicyConfig:
    entropy_threshold: float = 0.5

    def __post_init__(self) -> None:
        assert 0.0 <= self.entropy_threshold <= 1.0
