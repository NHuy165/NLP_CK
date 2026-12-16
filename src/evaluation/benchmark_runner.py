import time
from collections.abc import Callable

from src.benchmarks.core.benchmark_sample import BenchmarkSample
from src.domain.data_structures.generation_input import GenerationInput
from src.domain.ports.inbound.inference_engine import InferenceEngineInboundPort
from src.evaluation.answer_extractor import AnswerExtractor
from src.evaluation.benchmark_summary import (
    BenchmarkSummary,
    aggregate_benchmark_summary,
)
from src.evaluation.sample_result import SampleResult


class BenchmarkRunner:
    def __init__(
        self,
        engine: InferenceEngineInboundPort,
        prompt_formatter: Callable[[BenchmarkSample], str],
        extractor: AnswerExtractor,
        max_steps: int,
        temperature: float,
        max_candidate_tokens: int,
        cumulative_prob_threshold: float,
        seed_sample_fn: Callable[[str], None] | None = None,
    ) -> None:
        self.engine = engine
        self.prompt_formatter = prompt_formatter
        self.extractor = extractor
        self.max_steps = max_steps
        self.temperature = temperature
        self.max_candidate_tokens = max_candidate_tokens
        self.cumulative_prob_threshold = cumulative_prob_threshold
        self.seed_sample_fn = seed_sample_fn

    def run(
        self,
        samples: list[BenchmarkSample],
        on_sample_completed: Callable[[SampleResult], None] | None = None,
    ) -> BenchmarkSummary:
        assert len(samples) >= 1

        results: list[SampleResult] = []
        for sample in samples:
            result = self._evaluate_sample(sample)
            results.append(result)
            if on_sample_completed is not None:
                on_sample_completed(result)

        return aggregate_benchmark_summary(results)

    def _evaluate_sample(self, sample: BenchmarkSample) -> SampleResult:
        if self.seed_sample_fn is not None:
            self.seed_sample_fn(sample.sample_id)

        generation_input = GenerationInput(
            prompt=self.prompt_formatter(sample),
            max_steps=self.max_steps,
            temperature=self.temperature,
            max_candidate_tokens=self.max_candidate_tokens,
            cumulative_prob_threshold=self.cumulative_prob_threshold,
        )

        start_time = time.perf_counter()
        output = self.engine.generate(generation_input)
        elapsed_seconds = time.perf_counter() - start_time

        predicted_answer = self.extractor.extract(output.answer_segment, sample)
        gold_answer = (
            sample.answer_key.strip().upper()
            if sample.answer_key is not None
            else None
        )
        if gold_answer is None:
            is_correct = None
        elif predicted_answer is None:
            is_correct = False
        else:
            is_correct = self.extractor.is_correct(predicted_answer, gold_answer)

        return SampleResult(
            sample_id=sample.sample_id,
            gold_answer=gold_answer,
            predicted_answer=predicted_answer,
            is_correct=is_correct,
            explicit_tokens=output.explicit_tokens,
            explicit_steps=output.explicit_steps,
            latent_steps=output.latent_steps,
            latent_to_explicit_switches=output.latent_to_explicit_switches,
            explicit_to_latent_switches=output.explicit_to_latent_switches,
            avg_latent_entropy=output.avg_latent_entropy,
            avg_explicit_entropy=output.avg_explicit_entropy,
            elapsed_seconds=elapsed_seconds,
            generated_text=output.text,
        )
