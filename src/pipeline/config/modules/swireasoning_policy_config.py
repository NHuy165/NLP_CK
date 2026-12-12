from dataclasses import dataclass


@dataclass(frozen=True)
class SwiReasoningPolicyConfig:
    explicit_to_latent_window: int = 512
    max_switch_count: int | None = None
    convergence_inject_text: str = "</think>"

    def __post_init__(self) -> None:
        assert self.explicit_to_latent_window >= 0
        assert self.max_switch_count is None or self.max_switch_count >= 1
