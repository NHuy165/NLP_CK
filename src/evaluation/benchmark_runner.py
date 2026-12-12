import time
from collections.abc import Callable

from src.benchmarks.core.benchmark_sample import BenchmarkSample
from src.domain.data_structures.generation_input import GenerationInput
from src.domain.ports.inbound.inference_engine import InferenceEngineInboundPort
from src.evaluation.answer_extractor import AnswerExtractor
from src.evaluation.benchmark_summary import BenchmarkSummary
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
    ) -> None:
        self.engine = engine
        self.prompt_formatter = prompt_formatter
        self.extractor = extractor
        self.max_steps = max_steps
        self.temperature = temperature
        self.max_candidate_tokens = max_candidate_tokens
        self.cumulative_prob_threshold = cumulative_prob_threshold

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

        return self._aggregate_summary(results)

    def _evaluate_sample(self, sample: BenchmarkSample) -> SampleResult:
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

        predicted_answer = self.extractor.extract(output.answer_segment)
        gold_answer = sample.answer_key.strip().upper()
        is_correct = predicted_answer == gold_answer

        return SampleResult(
            sample_id=sample.sample_id,
            gold_answer=gold_answer,
            predicted_answer=predicted_answer,
            is_correct=is_correct,
            explicit_tokens=output.explicit_tokens,
            latent_steps=output.latent_steps,
            latent_to_explicit_switches=output.latent_to_explicit_switches,
            explicit_to_latent_switches=output.explicit_to_latent_switches,
            avg_latent_entropy=output.avg_latent_entropy,
            avg_explicit_entropy=output.avg_explicit_entropy,
            elapsed_seconds=elapsed_seconds,
            generated_text=output.text,
        )

    def _aggregate_summary(self, results: list[SampleResult]) -> BenchmarkSummary:
        total_samples = len(results)
        correct_count = sum(1 for r in results if r.is_correct)
        unparsed_count = sum(1 for r in results if r.predicted_answer is None)

        return BenchmarkSummary(
            total_samples=total_samples,
            correct_count=correct_count,
            unparsed_count=unparsed_count,
            accuracy=correct_count / total_samples,
            avg_explicit_tokens=sum(r.explicit_tokens for r in results) / total_samples,
            avg_latent_steps=sum(r.latent_steps for r in results) / total_samples,
            avg_latent_to_explicit_switches=sum(
                r.latent_to_explicit_switches for r in results
            )
            / total_samples,
            avg_explicit_to_latent_switches=sum(
                r.explicit_to_latent_switches for r in results
            )
            / total_samples,
            avg_latent_entropy=sum(r.avg_latent_entropy for r in results)
            / total_samples,
            avg_explicit_entropy=sum(r.avg_explicit_entropy for r in results)
            / total_samples,
            avg_elapsed_seconds=sum(r.elapsed_seconds for r in results) / total_samples,
            results=results,
        )
