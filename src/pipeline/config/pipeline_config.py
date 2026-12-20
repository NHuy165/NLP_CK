from dataclasses import dataclass, field
from typing import Any

from src.pipeline.config.modules.enums import (
    BenchmarkName,
    ImplementationProfile,
    LatentStepperName,
    PolicyName,
    PromptMode,
    StepperWrapperName,
)
from src.pipeline.config.modules.cross_thinking_policy_config import (
    CrossThinkingPolicyConfig,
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

POLICIES_WITHOUT_LATENT: set[PolicyName] = {
    PolicyName.ZERO_SHOT,
    PolicyName.PURE_EXPLICIT,
}

DEFAULT_WRAPPER_BY_POLICY: dict[PolicyName, StepperWrapperName] = {
    PolicyName.ZERO_SHOT: StepperWrapperName.NONE,
    PolicyName.PURE_EXPLICIT: StepperWrapperName.NONE,
    PolicyName.PURE_LATENT: StepperWrapperName.NONE,
    PolicyName.SOFT_THINKING: StepperWrapperName.NONE,
    PolicyName.SWI_REASONING: StepperWrapperName.SIGNAL_MIXING,
    PolicyName.SELAR: StepperWrapperName.CONTRASTIVE_REGULARIZATION,
    PolicyName.CROSS_THINKING: StepperWrapperName.NONE,
}

DEFAULT_STEPPER_OVERRIDES_BY_POLICY: dict[PolicyName, dict[str, Any]] = {
    PolicyName.ZERO_SHOT: {},
    PolicyName.PURE_EXPLICIT: {},
    PolicyName.PURE_LATENT: {},
    PolicyName.SOFT_THINKING: {},
    PolicyName.SWI_REASONING: {},
    PolicyName.SELAR: {
        "temperature": 1.0,
        "max_candidate_tokens": 3,
        "cumulative_prob_threshold": 1.0,
    },
    PolicyName.CROSS_THINKING: {},
}

assert set(DEFAULT_WRAPPER_BY_POLICY) == set(PolicyName)
assert set(DEFAULT_STEPPER_OVERRIDES_BY_POLICY) == set(PolicyName)


@dataclass(frozen=True)
class PipelineConfig:
    model: ModelConfig
    policy_name: PolicyName
    stepper: StepperConfig
    benchmark_name: BenchmarkName
    implementation_profile: ImplementationProfile = ImplementationProfile.PAPER
    prompt_mode: PromptMode = PromptMode.AUTO
    allow_ablation: bool = False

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
    cross_thinking: CrossThinkingPolicyConfig = field(
        default_factory=CrossThinkingPolicyConfig
    )
    benchmark_subset: str | None = None
    benchmark_split: str = "test"
    benchmark_domain: str | None = None
    benchmark_type: str | None = None

    def __post_init__(self) -> None:
        if self.benchmark_name != BenchmarkName.VBENCH and (
            self.benchmark_domain is not None or self.benchmark_type is not None
        ):
            raise ValueError("--domain and --type are only supported by VBENCH.")
        if self.benchmark_name != BenchmarkName.SEA_HELM and (
            self.benchmark_subset is not None
        ):
            raise ValueError("--benchmark-subset is only supported by SEA_HELM.")

        if self.policy_name in POLICIES_WITHOUT_LATENT:
            if self.stepper.latent_stepper_name != LatentStepperName.NONE:
                raise ValueError(f"{self.policy_name.value} does not use a latent stepper.")
            if self.stepper.wrapper_name != StepperWrapperName.NONE:
                raise ValueError(f"{self.policy_name.value} does not use a stepper wrapper.")
        elif self.stepper.latent_stepper_name == LatentStepperName.NONE:
            raise ValueError(f"{self.policy_name.value} requires a latent stepper.")

        if (
            self.policy_name == PolicyName.SELAR
            or self.stepper.wrapper_name
            == StepperWrapperName.CONTRASTIVE_REGULARIZATION
        ) and self.stepper.max_candidate_tokens < 2:
            raise ValueError("SeLaR/contrastive regularization requires at least two candidates.")

        if self.policy_name == PolicyName.ZERO_SHOT:
            if self.forced_answer.token_limit > self.generation.max_steps:
                raise ValueError("Zero-shot answer budget exceeds max_steps.")
        elif self.forced_answer.enabled and self.forced_answer.inject_text:
            if self.forced_answer.token_limit >= self.generation.max_steps:
                raise ValueError("Forced-answer budget must be smaller than max_steps.")

        if not self.allow_ablation:
            required_wrapper = DEFAULT_WRAPPER_BY_POLICY[self.policy_name]
            if self.stepper.wrapper_name != required_wrapper:
                raise ValueError(
                    f"Canonical {self.policy_name.value} requires wrapper "
                    f"{required_wrapper.value}; use --allow-ablation for overrides."
                )
