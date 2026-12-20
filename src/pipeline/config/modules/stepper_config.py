from dataclasses import dataclass

from src.pipeline.config.modules.enums import LatentStepperName, StepperWrapperName


@dataclass(frozen=True)
class StepperConfig:
    latent_stepper_name: LatentStepperName
    wrapper_name: StepperWrapperName
    temperature: float = 0.6
    max_candidate_tokens: int = 10
    cumulative_prob_threshold: float = 0.95
    sampling_top_k: int = 30
    min_p: float = 0.001
    gumbel_temperature: float = 0.5
    dirichlet_concentration_scale: float = 4.0

    def __post_init__(self) -> None:
        if self.temperature <= 0.0:
            raise ValueError("Stepper temperature must be positive.")
        if self.max_candidate_tokens < 1:
            raise ValueError("max_candidate_tokens (concept max_topk) must be at least 1.")
        if not 0.0 < self.cumulative_prob_threshold <= 1.0:
            raise ValueError("cumulative_prob_threshold must be in (0, 1].")
        if self.sampling_top_k < 1:
            raise ValueError("sampling_top_k must be at least 1.")
        if not 0.0 <= self.min_p <= 1.0:
            raise ValueError("min_p must be in [0, 1].")
        if self.gumbel_temperature <= 0.0:
            raise ValueError("gumbel_temperature must be positive.")
        if self.dirichlet_concentration_scale <= 0.0:
            raise ValueError("dirichlet_concentration_scale must be positive.")
