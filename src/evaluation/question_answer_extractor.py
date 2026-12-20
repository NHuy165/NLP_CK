from src.benchmarks.core.benchmark_sample import BenchmarkSample
from src.evaluation.qa_metrics import exact_match_score, token_f1_score
from src.evaluation.short_answer_extractor import ShortAnswerExtractor


class QuestionAnswerExtractor(ShortAnswerExtractor):
    """Extractive/generative QA scoring using normalized EM and token F1."""

    def is_correct(self, predicted_answer: str, gold_answer: str) -> bool:
        return bool(exact_match_score(predicted_answer, gold_answer))

    def score(
        self,
        predicted_answer: str,
        gold_answer: str,
        sample: BenchmarkSample | None = None,
    ) -> dict[str, float]:
        del sample
        return {
            "em": exact_match_score(predicted_answer, gold_answer),
            "f1": token_f1_score(predicted_answer, gold_answer),
        }
