from collections.abc import Callable

from src.benchmarks.core.benchmark_loader import BenchmarkLoader
from src.benchmarks.core.benchmark_sample import BenchmarkSample
from src.benchmarks.core.format_prompt import format_multiple_choice_prompt
from src.benchmarks.medqa.medqa_loader import MedQALoader
from src.domain.logic.inference_engine import InferenceEngine
from src.evaluation.answer_extractor import AnswerExtractor
from src.evaluation.benchmark_runner import BenchmarkRunner
from src.evaluation.multiple_choice_answer_extractor import (
    MultipleChoiceAnswerExtractor,
)
from src.pipeline.config.modules.enums import BenchmarkName
from src.pipeline.config.pipeline_config import PipelineConfig
from src.pipeline.factories.utils.seed_setter import set_sample_seed

PromptFormatter = Callable[[BenchmarkSample], str]

_BENCHMARK_LOADER_REGISTRY: dict[BenchmarkName, type[BenchmarkLoader]] = {
    BenchmarkName.MED_QA: MedQALoader,
}

_BENCHMARK_PROMPT_FORMATTER_REGISTRY: dict[BenchmarkName, PromptFormatter] = {
    BenchmarkName.MED_QA: format_multiple_choice_prompt,
}

_BENCHMARK_VALID_CHOICES: dict[BenchmarkName, set[str]] = {
    BenchmarkName.MED_QA: {"A", "B", "C", "D"},
}


def build_benchmark_loader(benchmark_name: BenchmarkName) -> BenchmarkLoader:
    assert benchmark_name in _BENCHMARK_LOADER_REGISTRY, (
        f"Unsupported benchmark: {benchmark_name}"
    )
    return _BENCHMARK_LOADER_REGISTRY[benchmark_name]()


def build_prompt_formatter(benchmark_name: BenchmarkName) -> PromptFormatter:
    assert benchmark_name in _BENCHMARK_PROMPT_FORMATTER_REGISTRY, (
        f"Unsupported benchmark: {benchmark_name}"
    )
    return _BENCHMARK_PROMPT_FORMATTER_REGISTRY[benchmark_name]


def build_answer_extractor(
    benchmark_name: BenchmarkName,
    think_end_text: str | None,
) -> AnswerExtractor:
    assert benchmark_name in _BENCHMARK_VALID_CHOICES, (
        f"Unsupported benchmark: {benchmark_name}"
    )
    return MultipleChoiceAnswerExtractor(
        valid_choices=_BENCHMARK_VALID_CHOICES[benchmark_name],
        think_end_text=think_end_text,
    )


def build_benchmark_runner(
    engine: InferenceEngine,
    config: PipelineConfig,
) -> BenchmarkRunner:
    prompt_formatter = build_prompt_formatter(config.benchmark_name)
    extractor = build_answer_extractor(
        config.benchmark_name,
        think_end_text=config.model.think_end_text,
    )
    gen = config.generation
    base_seed = gen.seed
    return BenchmarkRunner(
        engine=engine,
        prompt_formatter=prompt_formatter,
        extractor=extractor,
        max_steps=gen.max_steps,
        temperature=gen.temperature,
        max_candidate_tokens=gen.max_candidate_tokens,
        cumulative_prob_threshold=gen.cumulative_prob_threshold,
        seed_sample_fn=lambda sample_id: set_sample_seed(base_seed, sample_id),
    )
