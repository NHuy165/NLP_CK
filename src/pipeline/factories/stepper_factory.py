from src.domain.ports.outbound.data_ops import DataOpsOutboundPort
from src.domain.ports.outbound.latent_stepper import LatentStepperOutboundPort
from src.outbound_adapters.latent_steppers.base.dirichlet_soft_thinking_stepper import (
    DirichletSoftThinkingStepper,
)
from src.outbound_adapters.latent_steppers.base.gumbel_soft_thinking_stepper import (
    GumbelSoftThinkingStepper,
)
from src.outbound_adapters.latent_steppers.base.soft_thinking_stepper import (
    SoftThinkingStepper,
)
from src.outbound_adapters.latent_steppers.wrappers.contrastive_regularized_stepper import (
    ContrastiveRegularizedStepper,
)
from src.outbound_adapters.latent_steppers.wrappers.signal_mixing_stepper import (
    SignalMixingStepper,
)
from src.outbound_adapters.models.huggingface_causal_lm_base import (
    HuggingFaceCausalLMBase,
)
from src.pipeline.config.modules.enums import LatentStepperName, StepperWrapperName
from src.pipeline.config.pipeline_config import PipelineConfig
from src.pipeline.factories.utils.token_resolver import resolve_single_token_id


def build_base_latent_stepper(
    model: HuggingFaceCausalLMBase,
    data_ops: DataOpsOutboundPort,
    config: PipelineConfig,
) -> LatentStepperOutboundPort:
    stepper = config.stepper
    stepper_name = stepper.latent_stepper_name

    if stepper_name == LatentStepperName.SOFT_THINKING:
        return SoftThinkingStepper(
            model=model,
            data_ops=data_ops,
            temperature=stepper.temperature,
            max_candidate_tokens=stepper.max_candidate_tokens,
            cumulative_prob_threshold=stepper.cumulative_prob_threshold,
        )

    if stepper_name == LatentStepperName.GUMBEL_SOFT_THINKING:
        return GumbelSoftThinkingStepper(
            model=model,
            data_ops=data_ops,
            temperature=stepper.temperature,
            max_candidate_tokens=stepper.max_candidate_tokens,
            cumulative_prob_threshold=stepper.cumulative_prob_threshold,
            gumbel_temperature=stepper.gumbel_temperature,
        )

    if stepper_name == LatentStepperName.DIRICHLET_SOFT_THINKING:
        return DirichletSoftThinkingStepper(
            model=model,
            data_ops=data_ops,
            temperature=stepper.temperature,
            max_candidate_tokens=stepper.max_candidate_tokens,
            cumulative_prob_threshold=stepper.cumulative_prob_threshold,
            concentration_scale=stepper.dirichlet_concentration_scale,
        )

    raise ValueError(f"Unsupported latent stepper: {stepper_name}")


def build_latent_stepper(
    model: HuggingFaceCausalLMBase,
    data_ops: DataOpsOutboundPort,
    config: PipelineConfig,
) -> LatentStepperOutboundPort | None:
    if config.stepper.latent_stepper_name == LatentStepperName.NONE:
        return None

    base_stepper = build_base_latent_stepper(model, data_ops, config)
    wrapper_name = config.stepper.wrapper_name

    if wrapper_name == StepperWrapperName.NONE:
        return base_stepper

    if wrapper_name == StepperWrapperName.SIGNAL_MIXING:
        return SignalMixingStepper(
            base_stepper=base_stepper,
            model=model,
            data_ops=data_ops,
            think_start_token_id=resolve_single_token_id(
                model, config.model.think_start_text
            ),
            think_end_token_id=resolve_single_token_id(
                model, config.model.think_end_text
            ),
            initial_latent_mix_ratio=config.signal_mixing.initial_latent_mix_ratio,
            initial_explicit_mix_ratio=config.signal_mixing.initial_explicit_mix_ratio,
        )

    if wrapper_name == StepperWrapperName.CONTRASTIVE_REGULARIZATION:
        return ContrastiveRegularizedStepper(
            base_stepper=base_stepper,
            model=model,
            data_ops=data_ops,
            max_candidate_tokens=config.stepper.max_candidate_tokens,
            temperature=config.stepper.temperature,
        )

    raise ValueError(f"Unsupported stepper wrapper: {wrapper_name}")
