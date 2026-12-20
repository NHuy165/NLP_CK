from src.benchmarks.core.benchmark_sample import BenchmarkSample
from src.evaluation.numeric_comparator import numeric_answers_equal
from src.evaluation.short_answer_extractor import ShortAnswerExtractor


class NumericAnswerExtractor(ShortAnswerExtractor):
    """Short-answer extractor with the VI-GSM8K numeric-only comparator."""

    def is_correct(self, predicted_answer: str, gold_answer: str) -> bool:
        return numeric_answers_equal(predicted_answer, gold_answer)

    def score(
        self,
        predicted_answer: str,
        gold_answer: str,
        sample: BenchmarkSample | None = None,
    ) -> dict[str, float]:
        del sample
        return {"accuracy": float(self.is_correct(predicted_answer, gold_answer))}
