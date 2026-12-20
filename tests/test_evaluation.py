import unittest
from unittest.mock import patch

from src.benchmarks.core.benchmark_sample import BenchmarkSample
from src.benchmarks.core.benchmark_loader import BenchmarkSelection
from src.benchmarks.medqa.medqa_loader import MedQALoader
from src.benchmarks.sea_helm.sea_helm_loader import SeaHelmLoader
from src.benchmarks.vi_gsm8k.vi_gsm8k_loader import ViGSM8KLoader
from src.benchmarks.vi_hermes.vi_hermes_loader import _VIHERMES_DATA_URL
from src.benchmarks.vimqa.vimqa_loader import VIMQALoader
from src.domain.data_structures.generation_output import GenerationOutput
from src.evaluation.benchmark_runner import BenchmarkRunner
from src.evaluation.benchmark_summary import aggregate_benchmark_summary
from src.evaluation.metric_registry import metric_names_for_benchmark
from src.evaluation.multiple_choice_answer_extractor import (
    MultipleChoiceAnswerExtractor,
)
from src.evaluation.numeric_answer_extractor import NumericAnswerExtractor
from src.evaluation.numeric_comparator import numeric_answers_equal
from src.evaluation.question_answer_extractor import QuestionAnswerExtractor
from src.evaluation.rescore import rescore_sample_result
from src.evaluation.sample_result import SampleResult
from src.evaluation.short_answer_extractor import ShortAnswerExtractor
from src.pipeline.config.modules.enums import BenchmarkName
from src.pipeline.factories.benchmark_factory import build_answer_extractor


def make_result(
    sample_id: str = "sample",
    gold_answer: str | None = "answer",
    predicted_answer: str | None = "answer",
    is_correct: bool | None = True,
    *,
    answer_segment: str = "",
    generated_text: str = "",
    metric_scores: dict[str, float] | None = None,
) -> SampleResult:
    return SampleResult(
        sample_id=sample_id,
        gold_answer=gold_answer,
        predicted_answer=predicted_answer,
        is_correct=is_correct,
        explicit_tokens=0,
        explicit_steps=0,
        latent_steps=0,
        latent_to_explicit_switches=0,
        explicit_to_latent_switches=0,
        avg_latent_entropy=0.0,
        avg_explicit_entropy=0.0,
        elapsed_seconds=0.0,
        generated_text=generated_text,
        metric_scores=metric_scores or {},
        answer_segment=answer_segment,
    )


def make_generation_output(text: str, stop_reason: str = "UNKNOWN") -> GenerationOutput:
    return GenerationOutput(
        text=text,
        answer_segment=text,
        explicit_tokens=1,
        explicit_steps=1,
        latent_steps=0,
        latent_to_explicit_switches=0,
        explicit_to_latent_switches=0,
        avg_latent_entropy=0.0,
        avg_explicit_entropy=0.0,
        stop_reason=stop_reason,
    )


class NumericEvaluationTests(unittest.TestCase):
    def test_numeric_comparator_is_exact_and_preserves_negative_sign(self) -> None:
        extractor = NumericAnswerExtractor(None)
        self.assertEqual(extractor.extract(r"\boxed{-42}"), "-42")
        self.assertTrue(extractor.is_correct("-42", "-42"))
        self.assertFalse(extractor.is_correct("-42", "42"))
        self.assertTrue(numeric_answers_equal("1,000", "1000"))
        self.assertTrue(numeric_answers_equal("12,345,678.50", "12345678.5"))
        self.assertTrue(numeric_answers_equal("2.0", "2"))
        self.assertTrue(numeric_answers_equal("1/2", r"\frac{1}{2}"))
        self.assertTrue(numeric_answers_equal("-1/2", r"\dfrac{-1}{2}"))
        self.assertFalse(numeric_answers_equal("1,5", "1.5"))
        self.assertFalse(numeric_answers_equal("1,5", "1,5"))
        self.assertFalse(numeric_answers_equal("12,34", "1234"))
        self.assertFalse(numeric_answers_equal("1/0", "0"))


class ParserEvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.sample = BenchmarkSample(
            sample_id="mc",
            question="Choose.",
            options={"A": "first", "B": "second"},
            answer_key="A",
        )
        self.extractor = MultipleChoiceAnswerExtractor(
            set("ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
            think_end_text=None,
        )

    def test_mc_parser_uses_sample_options_and_rejects_ambiguity(self) -> None:
        self.assertEqual(self.extractor.extract(r"\boxed{b}", self.sample), "B")
        self.assertIsNone(self.extractor.extract(r"\boxed{Z}", self.sample))
        self.assertIsNone(self.extractor.extract(r"\boxed{A or B}", self.sample))
        self.assertIsNone(self.extractor.extract("Answer: A or B", self.sample))
        self.assertIsNone(self.extractor.extract("Option A is incorrect", self.sample))
        self.assertIsNone(self.extractor.extract("A is incorrect", self.sample))
        self.assertEqual(
            self.extractor.extract("A is incorrect. The correct answer is B", self.sample),
            "B",
        )

    def test_short_parser_accepts_truncated_explicit_box_only(self) -> None:
        extractor = ShortAnswerExtractor(None)
        self.assertEqual(extractor.extract(r"The final answer is \boxed{42"), "42")
        self.assertIsNone(extractor.extract(r"The final answer is \boxed{42 or 43"))
        self.assertIsNone(extractor.extract("Perhaps the answer is 42 or 43"))


class MetricEvaluationTests(unittest.TestCase):
    def test_qa_em_and_token_f1(self) -> None:
        extractor = QuestionAnswerExtractor(None)
        scores = extractor.score("Nhà thơ Nguyễn Du", "Nguyễn Du")
        self.assertEqual(scores["em"], 0.0)
        self.assertAlmostEqual(scores["f1"], 2 / 3)
        exact_scores = extractor.score(" Nguyễn   Du! ", "nguyễn du")
        self.assertEqual(exact_scores, {"em": 1.0, "f1": 1.0})

    def test_factory_and_registry_select_benchmark_metrics(self) -> None:
        self.assertIsInstance(
            build_answer_extractor(BenchmarkName.VI_GSM8K, None),
            NumericAnswerExtractor,
        )
        for benchmark in (BenchmarkName.VIMQA, BenchmarkName.VI_HERMES):
            self.assertIsInstance(
                build_answer_extractor(benchmark, None),
                QuestionAnswerExtractor,
            )
            self.assertEqual(metric_names_for_benchmark(benchmark), ("em", "f1"))
        unlabeled = BenchmarkSample("u", "q", {"A": "a", "B": "b"}, None)
        self.assertEqual(metric_names_for_benchmark(BenchmarkName.VMLU, unlabeled), ())
        labeled_qa = BenchmarkSample("q", "q", {}, "answer")
        self.assertEqual(
            metric_names_for_benchmark(BenchmarkName.SEA_HELM, labeled_qa),
            ("em", "f1"),
        )

    def test_unlabeled_summary_is_na_and_labeled_summary_has_metrics_and_ci(self) -> None:
        unlabeled = aggregate_benchmark_summary(
            [make_result(gold_answer=None, is_correct=None)]
        )
        self.assertIsNone(unlabeled.accuracy)
        self.assertIsNone(unlabeled.accuracy_ci)
        self.assertEqual(unlabeled.metrics, {})

        summary = aggregate_benchmark_summary(
            [
                make_result(
                    sample_id="one",
                    metric_scores={"em": 1.0, "f1": 0.5},
                ),
                make_result(
                    sample_id="two",
                    predicted_answer=None,
                    is_correct=False,
                    metric_scores={"em": 0.0, "f1": 0.0},
                ),
            ]
        )
        self.assertEqual(summary.accuracy, 0.5)
        self.assertEqual(summary.metrics, {"em": 0.5, "f1": 0.25})
        self.assertIsNotNone(summary.accuracy_ci)
        assert summary.accuracy_ci is not None
        self.assertLess(summary.accuracy_ci[0], 0.5)
        self.assertGreater(summary.accuracy_ci[1], 0.5)


class RescoreAndRunnerTests(unittest.TestCase):
    def test_public_rescore_uses_stored_text_without_an_engine(self) -> None:
        sample = BenchmarkSample("number", "q", {}, "1000")
        stored = make_result(
            sample_id="number",
            gold_answer=None,
            predicted_answer=None,
            is_correct=None,
            answer_segment=r"final \boxed{1,000}",
        )
        rescored = rescore_sample_result(stored, sample, NumericAnswerExtractor(None))
        self.assertEqual(rescored.predicted_answer, "1,000")
        self.assertTrue(rescored.is_correct)
        self.assertEqual(rescored.metric_scores, {"accuracy": 1.0})

        generated_only = make_result(
            sample_id="number",
            gold_answer=None,
            predicted_answer=None,
            is_correct=None,
            generated_text="#### 1000",
        )
        self.assertTrue(
            rescore_sample_result(
                generated_only,
                sample,
                NumericAnswerExtractor(None),
            ).is_correct
        )

    def test_runner_stores_answer_segment_stop_reason_and_metric_scores(self) -> None:
        class FakeEngine:
            def generate(self, generation_input):
                del generation_input
                return make_generation_output(
                    r"The final answer is \boxed{-42",
                    stop_reason="MAX_TOKENS",
                )

        runner = BenchmarkRunner(
            engine=FakeEngine(),
            prompt_formatter=lambda sample: sample.question,
            extractor=NumericAnswerExtractor(None),
            max_steps=1,
            temperature=0.0,
            max_candidate_tokens=1,
            cumulative_prob_threshold=1.0,
        )
        summary = runner.run([BenchmarkSample("n", "q", {}, "-42")])
        result = summary.results[0]
        self.assertEqual(result.predicted_answer, "-42")
        self.assertTrue(result.is_correct)
        self.assertEqual(result.answer_segment, r"The final answer is \boxed{-42")
        self.assertEqual(result.stop_reason, "MAX_TOKENS")
        self.assertEqual(result.metric_scores, {"accuracy": 1.0})

    def test_unparsed_labeled_prediction_is_zero_for_all_metrics(self) -> None:
        class FakeEngine:
            def generate(self, generation_input):
                del generation_input
                return make_generation_output("Perhaps A or B")

        sample = BenchmarkSample("q", "q", {}, "Hà Nội")
        runner = BenchmarkRunner(
            engine=FakeEngine(),
            prompt_formatter=lambda sample: sample.question,
            extractor=QuestionAnswerExtractor(None),
            max_steps=1,
            temperature=0.0,
            max_candidate_tokens=1,
            cumulative_prob_threshold=1.0,
        )
        result = runner.run([sample]).results[0]
        self.assertIsNone(result.predicted_answer)
        self.assertFalse(result.is_correct)
        self.assertEqual(result.metric_scores, {"em": 0.0, "f1": 0.0})


class DatasetRevisionTests(unittest.TestCase):
    def test_huggingface_loaders_pass_real_commit_revisions(self) -> None:
        cases = [
            (ViGSM8KLoader(), BenchmarkSelection(), "ea73073230d47321ee7f3b7e54934b827e13237a"),
            (VIMQALoader(), BenchmarkSelection(), "90a62d96d6577fab170198fd2706f31a50524cac"),
            (MedQALoader(), BenchmarkSelection(), "0fb93dd23a7339b6dcd27e241cb9b5eca62d4d18"),
            (
                SeaHelmLoader(),
                BenchmarkSelection(subset="NLU_QUESTION_ANSWERING"),
                "93c21c404ac2525fb9ff904093fe83a9450ee74f",
            ),
        ]
        for loader, selection, revision in cases:
            with self.subTest(loader=type(loader).__name__):
                with patch("datasets.load_dataset", return_value=[]) as load_dataset:
                    loader.load(limit=None, cache_dir=None, selection=selection)
                    self.assertEqual(load_dataset.call_args.kwargs["revision"], revision)
                    self.assertEqual(loader.dataset_identity()["revision"], revision)

    def test_vihermes_url_is_commit_pinned(self) -> None:
        self.assertNotIn("/main/", _VIHERMES_DATA_URL)
        self.assertIn("9cdbdb91b61f4552f10fe9642530a1afe6497f2f", _VIHERMES_DATA_URL)


if __name__ == "__main__":
    unittest.main()
