import argparse
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from src.pipeline.config.modules.enums import (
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
from src.pipeline.config.pipeline_config import (
    DEFAULT_STEPPER_OVERRIDES_BY_POLICY,
    DEFAULT_WRAPPER_BY_POLICY,
    POLICIES_WITHOUT_LATENT,
    PipelineConfig,
)

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

T = TypeVar("T", bound="DataclassInstance")


@dataclass(frozen=True)
class ExecutionOptions:
    limit: int | None
    output_root: Path
    run_dir: Path | None
    model_cache_dir: Path | None
    data_cache_dir: Path | None
    rescore_only: bool = False

    def __post_init__(self) -> None:
        if self.limit is not None and self.limit < 1:
            raise ValueError("--limit must be at least 1.")


def build_pipeline_and_execution_options(
    args: argparse.Namespace,
) -> tuple[PipelineConfig, ExecutionOptions]:
    policy_name: PolicyName = args.policy
    stepper_name = _resolve_stepper_name(policy_name, args.stepper)
    wrapper_name = _resolve_wrapper_name(policy_name, args.wrapper)

    model_config = _apply_overrides(
        ModelConfig(model_name=args.model),
        {
            "model_revision": args.model_revision,
            "model_dtype": args.model_dtype,
            "prob_dtype": args.prob_dtype,
            "device_map": args.device_map,
            "quantization": args.quantization,
            "think_start_text": args.think_start_text,
            "think_end_text": args.think_end_text,
        },
    )

    base_stepper_config = _apply_overrides(
        StepperConfig(
            latent_stepper_name=stepper_name,
            wrapper_name=wrapper_name,
        ),
        DEFAULT_STEPPER_OVERRIDES_BY_POLICY[policy_name],
    )
    stepper_config = _apply_overrides(
        base_stepper_config,
        {
            "temperature": args.stepper_temperature,
            "sampling_top_k": args.stepper_sampling_top_k,
            "min_p": args.stepper_min_p,
            "max_candidate_tokens": args.stepper_max_candidate_tokens,
            "cumulative_prob_threshold": args.stepper_cumulative_prob_threshold,
            "gumbel_temperature": args.gumbel_temperature,
            "dirichlet_concentration_scale": args.dirichlet_concentration_scale,
        },
    )

    generation_config = _apply_overrides(
        GenerationConfig(),
        {
            "max_steps": args.max_steps,
            "temperature": args.temperature,
            "max_candidate_tokens": args.max_candidate_tokens,
            "cumulative_prob_threshold": args.cumulative_prob_threshold,
            "min_p": args.min_p,
            "seed": args.seed,
            "deterministic": args.deterministic,
        },
    )

    forced_answer_config = _apply_overrides(
        ForcedAnswerConfig(),
        {
            "enabled": args.budget_forced_answer,
            "inject_text": args.forced_answer_inject_text,
            "token_limit": args.forced_answer_token_limit,
        },
    )

    signal_mixing_config = _apply_overrides(
        SignalMixingConfig(),
        {
            "initial_latent_mix_ratio": args.initial_latent_mix_ratio,
            "initial_explicit_mix_ratio": args.initial_explicit_mix_ratio,
        },
    )

    soft_thinking_config = _apply_overrides(
        SoftThinkingPolicyConfig(),
        {
            "entropy_threshold": args.soft_thinking_entropy_threshold,
            "min_confident_steps": args.soft_thinking_min_confident_steps,
        },
    )

    swireasoning_config = _apply_overrides(
        SwiReasoningPolicyConfig(),
        {
            "explicit_to_latent_window": args.swi_explicit_to_latent_window,
            "max_switch_count": args.swi_max_switch_count,
            "convergence_inject_text": args.swi_convergence_inject_text,
            "termination_inject_text": args.swi_termination_inject_text,
            "termination_token_limit": args.swi_termination_token_limit,
        },
    )

    selar_config = _apply_overrides(
        SeLaRPolicyConfig(),
        {
            "entropy_threshold": args.selar_entropy_threshold,
            "selar_topk": args.selar_topk,
            "generation_temperature": (
                args.selar_generation_temperature
                if args.selar_generation_temperature is not None
                else generation_config.temperature
            ),
            "generation_top_k": (
                args.selar_generation_top_k
                if args.selar_generation_top_k is not None
                else generation_config.max_candidate_tokens
            ),
            "generation_top_p": (
                args.selar_generation_top_p
                if args.selar_generation_top_p is not None
                else generation_config.cumulative_prob_threshold
            ),
            "generation_min_p": (
                args.selar_generation_min_p
                if args.selar_generation_min_p is not None
                else generation_config.min_p
            ),
            "selar_think_end_control": args.selar_think_end_control,
        },
    )

    cross_trigger_keywords = None
    if args.cross_trigger_keywords is not None:
        cross_trigger_keywords = tuple(
            keyword.strip()
            for keyword in args.cross_trigger_keywords.split(",")
            if keyword.strip()
        )
    cross_thinking_config = _apply_overrides(
        CrossThinkingPolicyConfig(),
        {
            "embedding_kl_threshold": args.cross_kl_threshold,
            "embedding_kl_temperature": args.cross_kl_temperature,
            "min_latent_steps": args.cross_min_latent_steps,
            "max_latent_steps": args.cross_max_latent_steps,
            "trigger_preset": args.cross_trigger_preset,
            "trigger_keywords": cross_trigger_keywords,
        },
    )

    pipeline_config = PipelineConfig(
        model=model_config,
        policy_name=policy_name,
        stepper=stepper_config,
        benchmark_name=args.benchmark,
        implementation_profile=(
            args.implementation_profile or ImplementationProfile.PAPER
        ),
        prompt_mode=args.prompt_mode or PromptMode.AUTO,
        allow_ablation=bool(args.allow_ablation),
        benchmark_subset=getattr(args, "benchmark_subset", None),
        benchmark_split=getattr(args, "benchmark_split", "test"),
        benchmark_domain=getattr(args, "domain", None),
        benchmark_type=getattr(args, "benchmark_type", None),
        generation=generation_config,
        forced_answer=forced_answer_config,
        signal_mixing=signal_mixing_config,
        soft_thinking=soft_thinking_config,
        swireasoning=swireasoning_config,
        selar=selar_config,
        cross_thinking=cross_thinking_config,
    )

    execution_options = ExecutionOptions(
        limit=args.limit,
        output_root=args.output_root,
        run_dir=args.run_dir,
        model_cache_dir=args.model_cache_dir,
        data_cache_dir=args.data_cache_dir,
        rescore_only=bool(getattr(args, "rescore_only", False)),
    )

    return pipeline_config, execution_options


def _resolve_stepper_name(
    policy_name: PolicyName,
    explicit_stepper: LatentStepperName | None,
) -> LatentStepperName:
    if explicit_stepper is not None:
        return explicit_stepper
    if policy_name in POLICIES_WITHOUT_LATENT:
        return LatentStepperName.NONE
    raise ValueError(f"--stepper is required when --policy is {policy_name.value}")


def _resolve_wrapper_name(
    policy_name: PolicyName,
    explicit_wrapper: StepperWrapperName | None,
) -> StepperWrapperName:
    if explicit_wrapper is not None:
        return explicit_wrapper
    return DEFAULT_WRAPPER_BY_POLICY[policy_name]


def _apply_overrides(base_config: T, overrides: dict[str, Any]) -> T:
    filtered = {k: v for k, v in overrides.items() if v is not None}
    if not filtered:
        return base_config
    return replace(base_config, **filtered)
