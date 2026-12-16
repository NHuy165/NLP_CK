from collections.abc import Callable

from src.benchmarks.core.benchmark_loader import (
    BenchmarkLoader,
)
from src.benchmarks.core.benchmark_sample import BenchmarkSample
from src.benchmarks.core.format_prompt import (
    format_multiple_choice_prompt,
    format_vietnamese_benchmark_prompt,
)
from src.benchmarks.medqa.medqa_loader import MedQALoader
from src.benchmarks.sea_helm.sea_helm_loader import SeaHelmLoader
from src.benchmarks.vbench.vbench_loader import VBenchLoader
from src.benchmarks.vi_gsm8k.vi_gsm8k_loader import ViGSM8KLoader
from src.benchmarks.vi_hermes.vi_hermes_loader import ViHermesLoader
from src.benchmarks.vimqa.vimqa_loader import VIMQALoader
from src.benchmarks.vmlu.vmlu_loader import VMLULoader
from src.domain.logic.inference_engine import InferenceEngine
from src.evaluation.answer_extractor import AnswerExtractor
from src.evaluation.benchmark_runner import BenchmarkRunner
from src.evaluation.multiple_choice_answer_extractor import (
    MultipleChoiceAnswerExtractor,
)
from src.evaluation.short_answer_extractor import (
    BenchmarkAnswerExtractor,
    ShortAnswerExtractor,
)
from src.pipeline.config.modules.enums import BenchmarkName
from src.pipeline.config.pipeline_config import PipelineConfig
from src.pipeline.factories.utils.seed_setter import set_sample_seed

PromptFormatter = Callable[[BenchmarkSample], str]

_BENCHMARK_LOADER_REGISTRY: dict[BenchmarkName, type[BenchmarkLoader]] = {
    BenchmarkName.MED_QA: MedQALoader,
    BenchmarkName.VBENCH: VBenchLoader,
    BenchmarkName.VMLU: VMLULoader,
    BenchmarkName.SEA_HELM: SeaHelmLoader,
    BenchmarkName.VI_GSM8K: ViGSM8KLoader,
    BenchmarkName.VIMQA: VIMQALoader,
    BenchmarkName.VI_HERMES: ViHermesLoader,
}

_BENCHMARK_PROMPT_FORMATTER_REGISTRY: dict[BenchmarkName, PromptFormatter] = {
    BenchmarkName.MED_QA: format_multiple_choice_prompt,
    BenchmarkName.VBENCH: format_vietnamese_benchmark_prompt,
    BenchmarkName.VMLU: format_vietnamese_benchmark_prompt,
    BenchmarkName.SEA_HELM: format_vietnamese_benchmark_prompt,
    BenchmarkName.VI_GSM8K: format_vietnamese_benchmark_prompt,
    BenchmarkName.VIMQA: format_vietnamese_benchmark_prompt,
    BenchmarkName.VI_HERMES: format_vietnamese_benchmark_prompt,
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
    if benchmark_name == BenchmarkName.MED_QA:
        return MultipleChoiceAnswerExtractor(
            valid_choices={"A", "B", "C", "D"},
            think_end_text=think_end_text,
        )
    if benchmark_name == BenchmarkName.VMLU:
        return MultipleChoiceAnswerExtractor(
            valid_choices={"A", "B", "C", "D", "E"},
            think_end_text=think_end_text,
        )
    if benchmark_name in {BenchmarkName.VBENCH, BenchmarkName.SEA_HELM}:
        return BenchmarkAnswerExtractor(think_end_text)
    if benchmark_name in {
        BenchmarkName.VI_GSM8K,
        BenchmarkName.VIMQA,
        BenchmarkName.VI_HERMES,
    }:
        return ShortAnswerExtractor(think_end_text)
    raise ValueError(f"Unsupported benchmark: {benchmark_name}")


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
