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
from src.pipeline.config.modules.enums import (
    ImplementationProfile,
    LatentStepperName,
    PolicyName,
    StepperWrapperName,
)
from src.pipeline.config.pipeline_config import PipelineConfig
from src.pipeline.factories.utils.token_resolver import resolve_single_token_id


def build_base_latent_stepper(
    model: HuggingFaceCausalLMBase,
    data_ops: DataOpsOutboundPort,
    config: PipelineConfig,
) -> LatentStepperOutboundPort:
    stepper = config.stepper
    stepper_name = stepper.latent_stepper_name
    official = config.implementation_profile == ImplementationProfile.OFFICIAL_SOURCE
    is_swi = config.policy_name == PolicyName.SWI_REASONING
    is_selar = config.policy_name == PolicyName.SELAR

    if is_swi and stepper_name != LatentStepperName.SOFT_THINKING:
        if not config.allow_ablation:
            raise ValueError(
                "Canonical Swi full-vocabulary reasoning supports only "
                "SOFT_THINKING; set allow_ablation for stochastic combinations."
            )

    common: dict[str, object] = {
        "temperature": stepper.temperature,
        "max_candidate_tokens": stepper.max_candidate_tokens,
        "cumulative_prob_threshold": stepper.cumulative_prob_threshold,
        "sampling_top_k": stepper.sampling_top_k,
        "min_p": stepper.min_p,
        "official_source": official,
        "raw_full_vocab": False,
        "min_p_is_relative": True,
    }
    if is_swi and stepper_name == LatentStepperName.SOFT_THINKING:
        # Both Swi definitions use p=softmax(raw_logits), T=1, over all tokens.
        common.update(
            temperature=1.0,
            cumulative_prob_threshold=1.0,
            official_source=False,
            raw_full_vocab=True,
        )
    elif is_selar:
        if official:
            common.update(
                temperature=config.selar.generation_temperature,
                max_candidate_tokens=config.selar.selar_topk,
                cumulative_prob_threshold=config.selar.generation_top_p,
                sampling_top_k=config.selar.generation_top_k,
                min_p=config.selar.generation_min_p,
                min_p_is_relative=False,
            )
        else:
            common.update(
                temperature=1.0,
                max_candidate_tokens=config.selar.selar_topk,
                cumulative_prob_threshold=1.0,
                official_source=False,
            )

    if stepper_name == LatentStepperName.SOFT_THINKING:
        return SoftThinkingStepper(model=model, data_ops=data_ops, **common)  # type: ignore[arg-type]

    if stepper_name == LatentStepperName.GUMBEL_SOFT_THINKING:
        return GumbelSoftThinkingStepper(
            model=model,
            data_ops=data_ops,
            gumbel_temperature=stepper.gumbel_temperature,
            **common,  # type: ignore[arg-type]
        )

    if stepper_name == LatentStepperName.DIRICHLET_SOFT_THINKING:
        return DirichletSoftThinkingStepper(
            model=model,
            data_ops=data_ops,
            concentration_scale=stepper.dirichlet_concentration_scale,
            **common,  # type: ignore[arg-type]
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
            max_candidate_tokens=getattr(
                base_stepper,
                "max_candidate_tokens",
                config.stepper.max_candidate_tokens,
            ),
            temperature=getattr(
                base_stepper,
                "temperature",
                config.stepper.temperature,
            ),
        )

    raise ValueError(f"Unsupported stepper wrapper: {wrapper_name}")
