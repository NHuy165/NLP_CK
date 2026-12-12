from dataclasses import dataclass

from src.pipeline.config.modules.enums import LatentStepperName, StepperWrapperName


@dataclass(frozen=True)
class StepperConfig:
    latent_stepper_name: LatentStepperName
    wrapper_name: StepperWrapperName
    temperature: float = 0.6
    max_candidate_tokens: int = 10
    cumulative_prob_threshold: float = 0.95
    gumbel_temperature: float = 0.5
    dirichlet_concentration_scale: float = 4.0

    def __post_init__(self) -> None:
        assert self.temperature > 0.0
        assert self.max_candidate_tokens >= 1
        assert 0.0 < self.cumulative_prob_threshold <= 1.0
        assert self.gumbel_temperature > 0.0
        assert self.dirichlet_concentration_scale > 0.0
