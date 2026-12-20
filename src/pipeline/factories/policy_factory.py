from src.domain.ports.outbound.data_ops import DataOpsOutboundPort
from src.domain.ports.outbound.switching_policy import SwitchingPolicyOutboundPort
from src.outbound_adapters.models.huggingface_causal_lm_base import (
    HuggingFaceCausalLMBase,
)
from src.outbound_adapters.switching_policies.math_symbol_tokens import (
    resolve_math_symbol_token_ids,
)
from src.outbound_adapters.switching_policies.pure_explicit_policy import (
    PureExplicitPolicy,
)
from src.outbound_adapters.switching_policies.pure_latent_policy import (
    PureLatentPolicy,
)
from src.outbound_adapters.switching_policies.selar_policy import SeLaRPolicy
from src.outbound_adapters.switching_policies.soft_thinking_policy import (
    SoftThinkingPolicy,
)
from src.outbound_adapters.switching_policies.swireasoning_policy import (
    SwiReasoningPolicy,
)
from src.outbound_adapters.switching_policies.zero_shot_policy import ZeroShotPolicy
from src.pipeline.config.modules.enums import (
    ImplementationProfile,
    LatentStepperName,
    PolicyName,
)
from src.pipeline.config.pipeline_config import PipelineConfig
from src.pipeline.factories.utils.token_resolver import (
    encode_optional_text,
    resolve_single_token_id,
)


def build_switching_policy(
    model: HuggingFaceCausalLMBase,
    data_ops: DataOpsOutboundPort,
    config: PipelineConfig,
) -> SwitchingPolicyOutboundPort:
    method = config.policy_name
    official = config.implementation_profile == ImplementationProfile.OFFICIAL_SOURCE
    stepper_name = getattr(
        getattr(config, "stepper", None),
        "latent_stepper_name",
        LatentStepperName.SOFT_THINKING,
    )
    stochastic_stepper = stepper_name != LatentStepperName.SOFT_THINKING
    # Zero-shot is intrinsically direct answering; all other methods treat the
    # forced-answer prefix as an opt-in budget controller.
    forced_inject_ids = (
        encode_optional_text(model, config.forced_answer.inject_text)
        if method == PolicyName.ZERO_SHOT or config.forced_answer.enabled
        else []
    )
    forced_limit = config.forced_answer.token_limit
    max_steps = config.generation.max_steps

    if method == PolicyName.ZERO_SHOT:
        if len(forced_inject_ids) + forced_limit > max_steps:
            raise ValueError(
                "Zero-shot budget exceeded: "
                f"len(inject)={len(forced_inject_ids)} + "
                f"token_limit={forced_limit} > max_steps={max_steps}"
            )
    elif forced_inject_ids and len(forced_inject_ids) + forced_limit >= max_steps:
        raise ValueError(
            "Forced-answer budget exceeded: "
            f"len(inject)={len(forced_inject_ids)} + "
            f"token_limit={forced_limit} >= max_steps={max_steps}"
        )

    if method == PolicyName.ZERO_SHOT:
        return ZeroShotPolicy(
            inject_token_ids=forced_inject_ids,
            forced_answer_token_limit=forced_limit,
        )

    if method == PolicyName.PURE_EXPLICIT:
        return PureExplicitPolicy(
            inject_token_ids=forced_inject_ids,
            forced_answer_token_limit=forced_limit,
            think_end_token_id=resolve_single_token_id(
                model, config.model.think_end_text
            ),
        )

    if method == PolicyName.PURE_LATENT:
        think_end_token_id = resolve_single_token_id(model, config.model.think_end_text)
        return PureLatentPolicy(
            think_end_inject_token_ids=[think_end_token_id],
            forced_answer_inject_token_ids=forced_inject_ids,
            forced_answer_token_limit=forced_limit,
            think_end_token_id=think_end_token_id,
            stochastic_transform=stochastic_stepper,
        )

    if method == PolicyName.SOFT_THINKING:
        think_end_token_id = resolve_single_token_id(model, config.model.think_end_text)
        return SoftThinkingPolicy(
            think_end_inject_token_ids=[think_end_token_id],
            forced_answer_inject_token_ids=forced_inject_ids,
            forced_answer_token_limit=forced_limit,
            entropy_threshold=config.soft_thinking.entropy_threshold,
            min_confident_steps=config.soft_thinking.min_confident_steps,
            think_end_token_id=think_end_token_id,
            data_ops=data_ops,
            temperature=config.stepper.temperature,
            stochastic_transform=stochastic_stepper,
        )

    if method == PolicyName.SWI_REASONING:
        swi = config.swireasoning
        return SwiReasoningPolicy(
            explicit_to_latent_window=swi.explicit_to_latent_window,
            max_switch_count=swi.max_switch_count,
            convergence_inject_token_ids=encode_optional_text(
                model, swi.convergence_inject_text
            ),
            termination_inject_token_ids=encode_optional_text(
                model, swi.termination_inject_text
            ),
            termination_token_limit=swi.termination_token_limit,
            forced_answer_inject_token_ids=forced_inject_ids,
            forced_answer_token_limit=forced_limit,
            think_end_token_id=resolve_single_token_id(
                model, config.model.think_end_text
            ),
            official_source=official,
            math_token_ids=(resolve_math_symbol_token_ids(model) if official else []),
        )

    if method == PolicyName.SELAR:
        think_end_control = config.selar.selar_think_end_control
        think_end_token_id = (
            resolve_single_token_id(model, config.model.think_end_text)
            if think_end_control
            else None
        )
        return SeLaRPolicy(
            data_ops=data_ops,
            max_candidate_tokens=config.selar.selar_topk,
            temperature=(
                config.selar.generation_temperature if official else 1.0
            ),
            entropy_threshold=config.selar.entropy_threshold,
            inject_token_ids=forced_inject_ids,
            forced_answer_token_limit=forced_limit,
            think_end_token_id=think_end_token_id,
            official_source=official,
            generation_top_k=config.selar.generation_top_k,
            generation_top_p=config.selar.generation_top_p,
            generation_min_p=config.selar.generation_min_p,
            math_token_ids=(resolve_math_symbol_token_ids(model) if official else []),
            think_end_control=think_end_control,
        )

    raise ValueError(f"Unsupported policy: {method}")
