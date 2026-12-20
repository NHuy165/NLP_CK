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

    def score(
        self,
        predicted_answer: str,
        gold_answer: str,
        sample: BenchmarkSample | None = None,
    ) -> dict[str, float]:
        """Score one labeled prediction without invoking a model.

        Extractors for QA benchmarks override this to expose their benchmark
        metrics. The default retains the original exact-match behavior.
        """
        del sample
        return {"accuracy": float(self.is_correct(predicted_answer, gold_answer))}
