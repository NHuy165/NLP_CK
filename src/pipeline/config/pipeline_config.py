from dataclasses import dataclass, field

from src.pipeline.config.modules.enums import (
    BenchmarkName,
    LatentStepperName,
    PolicyName,
    StepperWrapperName,
)
from src.pipeline.config.modules.forced_answer_config import ForcedAnswerConfig
from src.pipeline.config.modules.generation_config import GenerationConfig
from src.pipeline.config.modules.model_config import ModelConfig
from src.pipeline.config.modules.selar_policy_config import SeLaRPolicyConfig
from src.pipeline.config.modules.signal_mixing_config import SignalMixingConfig
from src.pipeline.config.modules.soft_thinking_policy_config import (
    SoftThinkingPolicyConfig,
)
from src.pipeline.config.modules.stepper_config import StepperConfig
from src.pipeline.config.modules.swireasoning_policy_config import (
    SwiReasoningPolicyConfig,
)

_POLICIES_WITHOUT_LATENT: set[PolicyName] = {
    PolicyName.ZERO_SHOT,
    PolicyName.PURE_EXPLICIT,
}


@dataclass(frozen=True)
class PipelineConfig:
    model: ModelConfig
    policy_name: PolicyName
    stepper: StepperConfig
    benchmark_name: BenchmarkName

    generation: GenerationConfig = field(default_factory=GenerationConfig)
    forced_answer: ForcedAnswerConfig = field(default_factory=ForcedAnswerConfig)
    signal_mixing: SignalMixingConfig = field(default_factory=SignalMixingConfig)
    soft_thinking: SoftThinkingPolicyConfig = field(
        default_factory=SoftThinkingPolicyConfig
    )
    swireasoning: SwiReasoningPolicyConfig = field(
        default_factory=SwiReasoningPolicyConfig
    )
    selar: SeLaRPolicyConfig = field(default_factory=SeLaRPolicyConfig)

    def __post_init__(self) -> None:
        if self.policy_name in _POLICIES_WITHOUT_LATENT:
            assert self.stepper.latent_stepper_name == LatentStepperName.NONE
            assert self.stepper.wrapper_name == StepperWrapperName.NONE
        else:
            assert self.stepper.latent_stepper_name != LatentStepperName.NONE

        if (
            self.policy_name == PolicyName.SELAR
            or self.stepper.wrapper_name
            == StepperWrapperName.CONTRASTIVE_REGULARIZATION
        ):
            assert self.stepper.max_candidate_tokens >= 2

        assert self.forced_answer.token_limit < self.generation.max_steps
