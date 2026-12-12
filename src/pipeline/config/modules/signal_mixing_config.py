from dataclasses import dataclass


@dataclass(frozen=True)
class SignalMixingConfig:
    initial_latent_mix_ratio: float = 0.7
    initial_explicit_mix_ratio: float = 0.7

    def __post_init__(self) -> None:
        assert 0.0 <= self.initial_latent_mix_ratio <= 1.0
        assert 0.0 <= self.initial_explicit_mix_ratio <= 1.0
