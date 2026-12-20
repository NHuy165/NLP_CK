from dataclasses import dataclass


@dataclass(frozen=True)
class SignalMixingConfig:
    initial_latent_mix_ratio: float = 0.7
    initial_explicit_mix_ratio: float = 0.7

    def __post_init__(self) -> None:
        if not 0.0 <= self.initial_latent_mix_ratio <= 1.0:
            raise ValueError("initial_latent_mix_ratio must be in [0, 1].")
        if not 0.0 <= self.initial_explicit_mix_ratio <= 1.0:
            raise ValueError("initial_explicit_mix_ratio must be in [0, 1].")
