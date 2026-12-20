from dataclasses import replace

from src.benchmarks.core.benchmark_sample import BenchmarkSample
from src.evaluation.answer_extractor import AnswerExtractor
from src.evaluation.sample_result import SampleResult


def rescore_sample_result(
    result: SampleResult,
    sample: BenchmarkSample,
    extractor: AnswerExtractor,
) -> SampleResult:
    """Re-extract and re-score stored generation output without model calls."""
    answer_segment = result.answer_segment or result.generated_text
    predicted_answer = extractor.extract(answer_segment, sample)
    gold_answer = sample.answer_key.strip() if sample.answer_key is not None else None

    if gold_answer is None:
        is_correct = None
        metric_scores: dict[str, float] = {}
    else:
        is_correct = (
            False
            if predicted_answer is None
            else extractor.is_correct(predicted_answer, gold_answer)
        )
        metric_scores = extractor.score(predicted_answer or "", gold_answer, sample)
        if predicted_answer is None:
            # Missing/unparsed output is incorrect for every applicable metric.
            metric_scores = {name: 0.0 for name in metric_scores}

    return replace(
        result,
        gold_answer=gold_answer,
        predicted_answer=predicted_answer,
        is_correct=is_correct,
        metric_scores=metric_scores,
        answer_segment=answer_segment,
    )
