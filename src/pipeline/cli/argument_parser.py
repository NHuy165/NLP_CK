import argparse
from dataclasses import MISSING, fields
from pathlib import Path
from typing import Any

from src.pipeline.cli.enum_parser import format_enum_choices, make_enum_parser
from src.pipeline.config.modules.enums import (
    BenchmarkName,
    CrossTriggerPreset,
    ImplementationProfile,
    LatentStepperName,
    ModelName,
    PolicyName,
    PromptMode,
    QuantizationMode,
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
)

DEFAULT_OUTPUT_ROOT = Path("outputs")


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run training-free latent/hybrid reasoning benchmark experiments."
    )
    _add_core_arguments(parser)
    _add_model_arguments(parser)
    _add_stepper_arguments(parser)
    _add_generation_arguments(parser)
    _add_forced_answer_arguments(parser)
    _add_policy_arguments(parser)
    _add_execution_arguments(parser)
    return parser


def _get_field_defaults(dataclass_type: type[Any]) -> dict[str, Any]:
    return {
        f.name: f.default for f in fields(dataclass_type) if f.default is not MISSING
    }


def _format_wrapper_defaults() -> str:
    entries = [
        f"{policy.value}->{wrapper.value.lower().replace('_', '-')}"
        for policy, wrapper in DEFAULT_WRAPPER_BY_POLICY.items()
        if wrapper != StepperWrapperName.NONE
    ]
    entries.append("others->none")
    return ", ".join(entries)


def _format_stepper_default(field_name: str, defaults: dict[str, Any]) -> str:
    parts = [f"default: {defaults[field_name]}"]
    for policy, overrides in DEFAULT_STEPPER_OVERRIDES_BY_POLICY.items():
        if field_name in overrides:
            parts.append(f"{policy.value}: {overrides[field_name]}")
    return "; ".join(parts)


def _add_core_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("Core experiment selection")
    group.add_argument(
        "--implementation-profile",
        type=make_enum_parser(ImplementationProfile),
        default=None,
        help=(
            "Algorithm compatibility profile "
            f"({format_enum_choices(ImplementationProfile)}; default: PAPER)."
        ),
    )
    group.add_argument(
        "--prompt-mode",
        type=make_enum_parser(PromptMode),
        default=None,
        help=(
            f"Prompt protocol ({format_enum_choices(PromptMode)}; "
            "default: AUTO, which selects DIRECT for ZERO_SHOT and COT otherwise)."
        ),
    )
    group.add_argument(
        "--allow-ablation",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Allow non-canonical wrappers/components and label the run as an ablation.",
    )
    group.add_argument(
        "--model",
        type=make_enum_parser(ModelName),
        required=True,
        help=f"Model name ({format_enum_choices(ModelName)}).",
    )
    group.add_argument(
        "--policy",
        type=make_enum_parser(PolicyName),
        required=True,
        help=f"Switching policy ({format_enum_choices(PolicyName)}).",
    )
    group.add_argument(
        "--benchmark",
        type=make_enum_parser(BenchmarkName),
        required=True,
        help=f"Benchmark name ({format_enum_choices(BenchmarkName)}).",
    )
    group.add_argument(
        "--benchmark-subset",
        type=str,
        default=None,
        help="Dataset subset; required for SEA_HELM (NLR_CAUSAL_REASONING, NLU_BELEBELE_MCQA, or NLU_QUESTION_ANSWERING).",
    )
    group.add_argument(
        "--benchmark-split",
        type=str,
        default="test",
        help="Dataset split (default: test; SEA_HELM uses the vi split).",
    )
    group.add_argument(
        "--domain",
        type=str,
        default=None,
        help="Optional VBench domain filter.",
    )
    group.add_argument(
        "--type",
        "--question-type",
        dest="benchmark_type",
        type=str,
        choices=("multiple_choice", "short_answer", "agent"),
        default=None,
        help="Optional VBench question type filter.",
    )
    group.add_argument(
        "--stepper",
        type=make_enum_parser(LatentStepperName),
        default=None,
        help=(
            f"Latent stepper ({format_enum_choices(LatentStepperName)}). "
            "Required for policies using latent reasoning; defaults to none for explicit-only baselines."
        ),
    )
    group.add_argument(
        "--wrapper",
        type=make_enum_parser(StepperWrapperName),
        default=None,
        help=(
            f"Stepper wrapper ({format_enum_choices(StepperWrapperName)}). "
            f"If omitted, auto-maps {_format_wrapper_defaults()}."
        ),
    )


def _add_model_arguments(parser: argparse.ArgumentParser) -> None:
    defaults = _get_field_defaults(ModelConfig)
    group = parser.add_argument_group("Model configuration")
    group.add_argument(
        "--model-revision",
        type=str,
        default=None,
        help="Immutable HuggingFace model/tokenizer commit SHA (default: pinned per model).",
    )
    group.add_argument(
        "--quantization",
        type=make_enum_parser(QuantizationMode),
        default=None,
        help=f"Quantization mode ({format_enum_choices(QuantizationMode)}; default: {defaults['quantization'].value.lower()}).",
    )
    group.add_argument(
        "--model-dtype",
        type=str,
        default=None,
        help=f"Model weight dtype (default: {defaults['model_dtype']}).",
    )
    group.add_argument(
        "--prob-dtype",
        type=str,
        default=None,
        help=f"Probability/entropy computation dtype (default: {defaults['prob_dtype']}).",
    )
    group.add_argument(
        "--device-map",
        type=str,
        default=None,
        help=f"HuggingFace device_map (default: {defaults['device_map']}).",
    )
    group.add_argument(
        "--think-start-text",
        type=str,
        default=None,
        help=f"Think start marker text (default: {defaults['think_start_text']!r}).",
    )
    group.add_argument(
        "--think-end-text",
        type=str,
        default=None,
        help=f"Think end marker text (default: {defaults['think_end_text']!r}).",
    )


def _add_stepper_arguments(parser: argparse.ArgumentParser) -> None:
    defaults = _get_field_defaults(StepperConfig)
    mix_defaults = _get_field_defaults(SignalMixingConfig)
    group = parser.add_argument_group("Latent stepper & wrapper hyperparameters")
    group.add_argument(
        "--stepper-temperature",
        type=float,
        default=None,
        help=f"Latent stepper sampling temperature ({_format_stepper_default('temperature', defaults)}).",
    )
    group.add_argument(
        "--stepper-sampling-top-k",
        type=int,
        default=None,
        help="Wide sampling top-k applied before top-p and concept truncation (default: 30).",
    )
    group.add_argument(
        "--stepper-min-p",
        type=float,
        default=None,
        help=f"Optional min-p filter before concept truncation (default: {defaults['min_p']}).",
    )
    group.add_argument(
        "--stepper-max-candidate-tokens",
        type=int,
        default=None,
        help=f"Maximum concept tokens after sampling filters ({_format_stepper_default('max_candidate_tokens', defaults)}).",
    )
    group.add_argument(
        "--stepper-cumulative-prob-threshold",
        type=float,
        default=None,
        help=f"Top-p threshold for latent stepper ({_format_stepper_default('cumulative_prob_threshold', defaults)}).",
    )
    group.add_argument(
        "--gumbel-temperature",
        type=float,
        default=None,
        help=f"Gumbel-Softmax temperature ({_format_stepper_default('gumbel_temperature', defaults)}).",
    )
    group.add_argument(
        "--dirichlet-concentration-scale",
        type=float,
        default=None,
        help=f"Dirichlet concentration scale gamma ({_format_stepper_default('dirichlet_concentration_scale', defaults)}).",
    )
    group.add_argument(
        "--initial-latent-mix-ratio",
        type=float,
        default=None,
        help=f"SignalMixing initial latent ratio (default: {mix_defaults['initial_latent_mix_ratio']}).",
    )
    group.add_argument(
        "--initial-explicit-mix-ratio",
        type=float,
        default=None,
        help=f"SignalMixing initial explicit ratio (default: {mix_defaults['initial_explicit_mix_ratio']}).",
    )


def _add_generation_arguments(parser: argparse.ArgumentParser) -> None:
    defaults = _get_field_defaults(GenerationConfig)
    group = parser.add_argument_group("Generation hyperparameters")
    group.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help=f"Maximum generation steps per sample (default: {defaults['max_steps']}).",
    )
    group.add_argument(
        "--temperature",
        type=float,
        default=None,
        help=f"Explicit token sampling temperature (default: {defaults['temperature']}).",
    )
    group.add_argument(
        "--max-candidate-tokens",
        type=int,
        default=None,
        help=f"Explicit top-k candidate tokens (default: {defaults['max_candidate_tokens']}).",
    )
    group.add_argument(
        "--cumulative-prob-threshold",
        type=float,
        default=None,
        help=f"Explicit top-p threshold (default: {defaults['cumulative_prob_threshold']}).",
    )
    group.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Request deterministic Torch kernels (default: true; warn-only for unsupported ops).",
    )
    group.add_argument(
        "--min-p",
        type=float,
        default=None,
        help=f"Minimum-probability sampling filter (default: {defaults['min_p']}).",
    )
    group.add_argument(
        "--seed",
        type=int,
        default=None,
        help=f"Random seed (default: {defaults['seed']}).",
    )


def _add_forced_answer_arguments(parser: argparse.ArgumentParser) -> None:
    defaults = _get_field_defaults(ForcedAnswerConfig)
    group = parser.add_argument_group("Harness budget forced-answer (disabled by default)")
    group.add_argument(
        "--budget-forced-answer",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Reserve answer tokens and inject the forced prefix near max_steps. "
            "Disabled by default because it changes the algorithms' stopping behavior."
        ),
    )
    group.add_argument(
        "--forced-answer-inject-text",
        type=str,
        default=None,
        help=f"Text injected when budget is exhausted (default: {defaults['inject_text']!r}).",
    )
    group.add_argument(
        "--forced-answer-token-limit",
        type=int,
        default=None,
        help=f"Max tokens after forced answer injection (default: {defaults['token_limit']}).",
    )


def _add_policy_arguments(parser: argparse.ArgumentParser) -> None:
    soft_defaults = _get_field_defaults(SoftThinkingPolicyConfig)
    swi_defaults = _get_field_defaults(SwiReasoningPolicyConfig)
    selar_defaults = _get_field_defaults(SeLaRPolicyConfig)
    cross_defaults = _get_field_defaults(CrossThinkingPolicyConfig)
    group = parser.add_argument_group("Policy-specific hyperparameters")
    group.add_argument(
        "--soft-thinking-entropy-threshold",
        type=float,
        default=None,
        help=f"SoftThinking cold-stop entropy threshold (default: {soft_defaults['entropy_threshold']}).",
    )
    group.add_argument(
        "--soft-thinking-min-confident-steps",
        type=int,
        default=None,
        help=f"SoftThinking cold-stop min confident steps (default: {soft_defaults['min_confident_steps']}).",
    )
    group.add_argument(
        "--swi-explicit-to-latent-window",
        type=int,
        default=None,
        help=f"SwiReasoning explicit-to-latent dwell window (default: {swi_defaults['explicit_to_latent_window']}).",
    )
    group.add_argument(
        "--swi-max-switch-count",
        type=int,
        default=None,
        help=f"SwiReasoning max switch count (default: {swi_defaults['max_switch_count']}).",
    )
    group.add_argument(
        "--swi-convergence-inject-text",
        type=str,
        default=None,
        help=f"SwiReasoning convergence inject text (default: {swi_defaults['convergence_inject_text']!r}).",
    )
    group.add_argument(
        "--swi-termination-inject-text",
        type=str,
        default=None,
        help="SwiReasoning switch-count termination prefix (separate from budget forced answer).",
    )
    group.add_argument(
        "--swi-termination-token-limit",
        type=int,
        default=None,
        help=f"SwiReasoning switch-count answer budget (default: {swi_defaults['termination_token_limit']}).",
    )
    group.add_argument(
        "--selar-entropy-threshold",
        type=float,
        default=None,
        help=f"SeLaR normalized entropy threshold (default: {selar_defaults['entropy_threshold']}).",
    )
    group.add_argument(
        "--selar-topk",
        type=int,
        default=None,
        help=f"Candidates used for SeLaR entropy/soft embedding (default: {selar_defaults['selar_topk']}).",
    )
    group.add_argument(
        "--selar-generation-temperature",
        type=float,
        default=None,
        help="Official-source entropy filter temperature (default: follows --temperature).",
    )
    group.add_argument(
        "--selar-generation-top-k",
        type=int,
        default=None,
        help="Official-source entropy filter top-k (default: follows --max-candidate-tokens).",
    )
    group.add_argument(
        "--selar-generation-top-p",
        type=float,
        default=None,
        help="Official-source entropy filter top-p (default: follows --cumulative-prob-threshold).",
    )
    group.add_argument(
        "--selar-generation-min-p",
        type=float,
        default=None,
        help="Official-source entropy filter min-p (default: follows --min-p).",
    )
    group.add_argument(
        "--selar-think-end-control",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable the DeepSeek-specific think-end controller (disabled in both canonical profiles).",
    )
    group.add_argument(
        "--cross-kl-threshold",
        type=float,
        default=None,
        help=(
            "Cross-Thinking latent->explicit threshold: switch when embedding KL "
            f"is below this value (default: {cross_defaults['embedding_kl_threshold']})."
        ),
    )
    group.add_argument(
        "--cross-kl-temperature",
        type=float,
        default=None,
        help=(
            "Softmax temperature for projecting embeddings to vocabulary "
            f"distributions (default: {cross_defaults['embedding_kl_temperature']})."
        ),
    )
    group.add_argument(
        "--cross-min-latent-steps",
        type=int,
        default=None,
        help=f"Minimum latent steps before KL can exit (default: {cross_defaults['min_latent_steps']}).",
    )
    group.add_argument(
        "--cross-max-latent-steps",
        type=int,
        default=None,
        help="Optional maximum consecutive latent steps before forced explicit exit.",
    )
    group.add_argument(
        "--cross-trigger-preset",
        type=make_enum_parser(CrossTriggerPreset),
        default=None,
        help=(
            "Connector preset for Cross-Thinking (bilingual, vi, en, none; "
            "default: bilingual)."
        ),
    )
    group.add_argument(
        "--cross-trigger-keywords",
        type=str,
        default=None,
        help=(
            "Comma-separated extra trigger words/phrases appended to the selected "
            "preset (phrases may contain spaces)."
        ),
    )


def _add_execution_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("Execution & storage paths")
    group.add_argument(
        "--rescore-only",
        action="store_true",
        help=(
            "Re-parse and re-score stored generations without loading the model. "
            "Input fingerprints must match the current dataset."
        ),
    )
    group.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of benchmark samples to evaluate (default: all).",
    )
    group.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help=f"Root directory for auto-named runs (default: {DEFAULT_OUTPUT_ROOT}).",
    )
    group.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Explicit run output directory (overrides --output-root/<auto-run-name>).",
    )
    group.add_argument(
        "--model-cache-dir",
        type=Path,
        default=None,
        help="Optional HuggingFace model cache directory.",
    )
    group.add_argument(
        "--data-cache-dir",
        type=Path,
        default=None,
        help="Optional HuggingFace datasets cache directory.",
    )
