from dataclasses import dataclass


@dataclass(frozen=True)
class SwiReasoningPolicyConfig:
    explicit_to_latent_window: int = 512
    max_switch_count: int | None = None
    convergence_inject_text: str = "</think>"
    termination_inject_text: str = "</think>\n\nThe final answer is"
    termination_token_limit: int = 32

    def __post_init__(self) -> None:
        if self.explicit_to_latent_window < 0:
            raise ValueError("explicit_to_latent_window must be non-negative.")
        if self.max_switch_count is not None and self.max_switch_count < 1:
            raise ValueError("max_switch_count must be None or at least 1.")
        if self.termination_token_limit < 1:
            raise ValueError("termination_token_limit must be at least 1.")
