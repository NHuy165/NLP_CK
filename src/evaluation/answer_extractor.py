from abc import ABC, abstractmethod

from src.benchmarks.core.benchmark_sample import BenchmarkSample


class AnswerExtractor(ABC):
    @abstractmethod
    def extract(
        self,
        answer_segment: str,
        sample: BenchmarkSample | None = None,
    ) -> str | None:
        pass

    def is_correct(self, predicted_answer: str, gold_answer: str) -> bool:
        return predicted_answer == gold_answer
