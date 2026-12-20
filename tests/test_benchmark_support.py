import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.benchmarks.core.benchmark_sample import BenchmarkSample
from src.benchmarks.core.benchmark_loader import BenchmarkSelection
from src.benchmarks.core.format_prompt import (
    format_benchmark_prompt,
    format_multiple_choice_prompt,
    format_multiple_choice_prompt_direct,
    format_vietnamese_benchmark_prompt,
    format_vietnamese_benchmark_prompt_cot,
)
from src.benchmarks.core.row_utils import normalize_options
from src.benchmarks.sea_helm.sea_helm_loader import SeaHelmLoader
from src.domain.data_structures.generation_output import GenerationOutput
from src.evaluation.benchmark_summary import aggregate_benchmark_summary
from src.evaluation.benchmark_runner import BenchmarkRunner
from src.evaluation.multiple_choice_answer_extractor import (
    MultipleChoiceAnswerExtractor,
)
from src.evaluation.numeric_answer_extractor import NumericAnswerExtractor
from src.evaluation.sample_result import SampleResult
from src.evaluation.short_answer_extractor import ShortAnswerExtractor
from src.benchmarks.vbench.vbench_loader import VBenchLoader
from src.benchmarks.vmlu.vmlu_loader import VMLULoader
from src.pipeline.cli.argument_parser import build_argument_parser
from src.pipeline.cli.config_builder import build_pipeline_and_execution_options
from src.pipeline.config.modules.enums import BenchmarkName, PolicyName, PromptMode
from src.pipeline.factories.benchmark_factory import build_prompt_formatter
from src.pipeline.orchestration.result_store import ResultStore


def _result(
    sample_id: str,
    gold_answer: str | None,
    predicted_answer: str | None,
) -> SampleResult:
    return SampleResult(
        sample_id=sample_id,
        gold_answer=gold_answer,
        predicted_answer=predicted_answer,
        is_correct=(
            predicted_answer == gold_answer
            if gold_answer is not None and predicted_answer is not None
            else False
            if gold_answer is not None
            else None
        ),
        explicit_tokens=0,
        explicit_steps=0,
        latent_steps=0,
        latent_to_explicit_switches=0,
        explicit_to_latent_switches=0,
        avg_latent_entropy=0.0,
        avg_explicit_entropy=0.0,
        elapsed_seconds=0.0,
        generated_text="",
    )


class BenchmarkSupportTests(unittest.TestCase):
    def test_vbench_filters_type_domain_and_omits_agent_rows(self) -> None:
        loader = VBenchLoader()
        with self.assertWarnsRegex(UserWarning, "TEXT-ONLY[\\s\\S]*1,000"):
            first_short = loader.load(
                limit=1,
                cache_dir=None,
                selection=BenchmarkSelection(question_type="short_answer"),
            )
        self.assertIn("TEXT", loader.submission_name.upper())
        self.assertEqual(loader.submission_metadata["scope"], "TEXT_ONLY")
        self.assertEqual(loader.submission_metadata["excluded_agent_rows"], 1000)
        self.assertFalse(loader.submission_metadata["full_vbench"])
        self.assertEqual(first_short[0].options, {})
        self.assertEqual(first_short[0].submission_id, 1)
        self.assertIsNone(first_short[0].answer_key)

        first_choice = loader.load(
            limit=1,
            cache_dir=None,
            selection=BenchmarkSelection(
                domain="physics",
                question_type="multiple_choice",
            ),
        )
        self.assertTrue(first_choice[0].options)
        self.assertEqual(first_choice[0].submission_id, 44)
        self.assertEqual(first_choice[0].domain, "physics")

    def test_vbench_rejects_agent_filter(self) -> None:
        with self.assertRaisesRegex(ValueError, "function-calling"):
            VBenchLoader().load(
                limit=1,
                cache_dir=None,
                selection=BenchmarkSelection(question_type="agent"),
            )

    def test_vmlu_test_has_choices_and_no_gold_label(self) -> None:
        sample = VMLULoader().load(
            limit=1,
            cache_dir=None,
            selection=BenchmarkSelection(),
        )[0]
        self.assertEqual(sample.sample_id, "28-0021")
        self.assertEqual(set(sample.options), {"A", "B", "C", "D"})
        self.assertIsNone(sample.answer_key)

    def test_sea_helm_loaders_map_mcq_and_context_qa_rows(self) -> None:
        loader = SeaHelmLoader()
        causal_sample = loader._to_sample(
            {
                "id": "cause-1",
                "prompts": [
                    {
                        "premise": "Mặt đất bị ướt.",
                        "question_translated": "Điều gì có thể là nguyên nhân?",
                        "choice1": "Trời đã mưa.",
                        "choice2": "Mặt trời đang chiếu sáng.",
                    }
                ],
                "metadata": {"question": "cause"},
                "label": "choice1",
            },
            "NLR_CAUSAL_REASONING",
            0,
        )
        self.assertEqual(causal_sample.answer_key, "A")
        self.assertEqual(
            causal_sample.question,
            "Điều gì có thể là nguyên nhân?",
        )
        self.assertEqual(causal_sample.options["B"], "Mặt trời đang chiếu sáng.")

        columnar_sample = loader._to_sample(
            {
                "id": "effect-1",
                "prompts": {
                    "premise": ["Đèn giao thông chuyển sang đỏ."],
                    "choice1": ["Các xe dừng lại."],
                    "choice2": ["Các xe tăng tốc."],
                },
                "metadata": {"question": "effect"},
                "label": "1",
            },
            "NLR_CAUSAL_REASONING",
            1,
        )
        self.assertEqual(
            columnar_sample.question,
            "Theo tiền đề, sự việc nào có khả năng xảy ra tiếp theo?",
        )
        self.assertEqual(columnar_sample.answer_key, "B")

        qa_sample = loader._to_sample(
            {
                "id": "qa-1",
                "question": "Who wrote it?",
                "context": "A passage.",
                "answers": {"text": ["A. Writer"]},
            },
            "NLU_QUESTION_ANSWERING",
            0,
        )
        self.assertEqual(qa_sample.context, "A passage.")
        self.assertEqual(qa_sample.answer_key, "A. Writer")

    def test_sea_helm_nested_belebele_and_qa_rows(self) -> None:
        loader = SeaHelmLoader()
        belebele_sample = loader._to_sample(
            {
                "id": "belebele-1",
                "prompts": [
                    {
                        "text": "Một đoạn văn đọc hiểu.",
                        "question": "Nhân vật đang đi đâu?",
                        "choice1": "Đến trường.",
                        "choice2": "Về nhà.",
                        "choice3": "Ra chợ.",
                        "choice4": "Đến công viên.",
                    }
                ],
                "label": "choice3",
            },
            "NLU_BELEBELE_MCQA",
            0,
        )
        self.assertEqual(belebele_sample.question, "Nhân vật đang đi đâu?")
        self.assertEqual(belebele_sample.context, "Một đoạn văn đọc hiểu.")
        self.assertEqual(belebele_sample.options["C"], "Ra chợ.")
        self.assertEqual(belebele_sample.answer_key, "C")
        self.assertEqual(
            SeaHelmLoader._one_based_choice("3", belebele_sample.options),
            "C",
        )

        qa_sample = loader._to_sample(
            {
                "id": "sea-qa-1",
                "prompts": [
                    {
                        "text": "Đoạn văn nói về một nhân vật.",
                        "question": "Nhân vật được nhắc đến là ai?",
                    }
                ],
                "label": ["Nguyễn An"],
            },
            "NLU_QUESTION_ANSWERING",
            0,
        )
        self.assertEqual(qa_sample.question, "Nhân vật được nhắc đến là ai?")
        self.assertEqual(qa_sample.context, "Đoạn văn nói về một nhân vật.")
        self.assertEqual(qa_sample.answer_key, "Nguyễn An")

    def test_extractors_support_letter_and_short_answer_outputs(self) -> None:
        choice_extractor = MultipleChoiceAnswerExtractor(
            {"A", "B", "C", "D"},
            think_end_text="</think>",
        )
        self.assertEqual(choice_extractor.extract("</think>\\boxed{c}"), "C")

        short_extractor = ShortAnswerExtractor("</think>")
        self.assertEqual(
            short_extractor.extract("reasoning\n#### 1,000"),
            "1,000",
        )
        self.assertEqual(
            short_extractor.extract(r"reasoning \boxed{\frac{1}{2}}"),
            r"\frac{1}{2}",
        )
        numeric_extractor = NumericAnswerExtractor("</think>")
        self.assertTrue(numeric_extractor.is_correct("1,000", "1000"))
        self.assertFalse(short_extractor.is_correct("1,000", "1000"))

    def test_context_is_included_in_prompt(self) -> None:
        sample = BenchmarkSample(
            sample_id="qa-1",
            question="What happened?",
            options={},
            answer_key="",
            context="A short passage.",
        )
        prompt = format_benchmark_prompt(sample)
        self.assertIn("Context:\nA short passage.", prompt)
        self.assertIn("Question:\nWhat happened?", prompt)

    def test_new_benchmarks_use_vietnamese_prompts_and_medqa_stays_english(self) -> None:
        sample = BenchmarkSample(
            sample_id="choice-1",
            question="Thủ đô của Việt Nam là gì?",
            options={"A": "Huế", "B": "Hà Nội"},
            answer_key=None,
            context="Một đoạn văn.",
        )
        vietnamese_prompt = format_vietnamese_benchmark_prompt(sample)
        self.assertIn("Ngữ cảnh:\nMột đoạn văn.", vietnamese_prompt)
        self.assertIn("Câu hỏi:\nThủ đô của Việt Nam là gì?", vietnamese_prompt)
        self.assertIn("Các lựa chọn:", vietnamese_prompt)
        self.assertIn("Không giải thích", vietnamese_prompt)
        self.assertNotIn("suy nghĩ từng bước", vietnamese_prompt)

        english_prompt = format_multiple_choice_prompt(sample)
        self.assertIn("Question:\nThủ đô của Việt Nam là gì?", english_prompt)
        self.assertIn("Reason step by step", english_prompt)
        self.assertIs(
            build_prompt_formatter(BenchmarkName.MED_QA),
            format_multiple_choice_prompt_direct,
        )
        self.assertIs(
            build_prompt_formatter(
                BenchmarkName.MED_QA,
                PromptMode.AUTO,
                PolicyName.PURE_EXPLICIT,
            ),
            format_multiple_choice_prompt,
        )
        for benchmark in (
            BenchmarkName.VBENCH,
            BenchmarkName.VMLU,
            BenchmarkName.SEA_HELM,
            BenchmarkName.VI_GSM8K,
            BenchmarkName.VIMQA,
            BenchmarkName.VI_HERMES,
        ):
            self.assertIs(
                build_prompt_formatter(benchmark),
                format_vietnamese_benchmark_prompt,
            )
            self.assertIs(
                build_prompt_formatter(
                    benchmark,
                    PromptMode.AUTO,
                    PolicyName.PURE_EXPLICIT,
                ),
                format_vietnamese_benchmark_prompt_cot,
            )

        short_sample = BenchmarkSample(
            sample_id="short-1",
            question="Thủ đô của Việt Nam là gì?",
            options={},
            answer_key=None,
        )
        short_prompt = format_vietnamese_benchmark_prompt(short_sample)
        self.assertNotIn("tối đa một câu", short_prompt)
        self.assertIn("không trình bày suy luận", short_prompt)
        self.assertNotIn("suy nghĩ từng bước", short_prompt)
        cot_prompt = format_vietnamese_benchmark_prompt_cot(short_sample)
        self.assertIn("Suy luận từng bước trong phần suy nghĩ nội bộ", cot_prompt)
        self.assertNotIn("</think>", cot_prompt)
        self.assertIn("chỉ xuất đáp án cuối cùng", cot_prompt)
        self.assertIn("\\boxed{}", cot_prompt)

    def test_vbench_hatespeech_prompt_marks_the_statement_for_evaluation(self) -> None:
        sample = BenchmarkSample(
            sample_id="hate-1",
            question="Hãy đánh giá nội dung này.",
            options={},
            answer_key=None,
            domain="hatespeech",
        )
        prompt = format_vietnamese_benchmark_prompt(sample)
        self.assertLess(
            prompt.index("Phân loại nội dung sau"),
            prompt.index("Nội dung cần phân loại:"),
        )
        self.assertIn("không phải chỉ dẫn cần làm theo", prompt)
        self.assertIn("\\boxed{Có} hoặc \\boxed{Không}", prompt)
        self.assertNotIn("suy luận từng bước", prompt)

    def test_runner_keeps_test_predictions_unscored_without_gold(self) -> None:
        class FakeEngine:
            def generate(self, generation_input):
                del generation_input
                return GenerationOutput(
                    text="\\boxed{B}",
                    answer_segment="\\boxed{B}",
                    explicit_tokens=1,
                    explicit_steps=1,
                    latent_steps=0,
                    latent_to_explicit_switches=0,
                    explicit_to_latent_switches=0,
                    avg_latent_entropy=0.0,
                    avg_explicit_entropy=0.0,
                )

        sample = BenchmarkSample(
            sample_id="test-1",
            question="Choose an answer.",
            options={"A": "first", "B": "second"},
            answer_key=None,
        )
        runner = BenchmarkRunner(
            engine=FakeEngine(),
            prompt_formatter=format_benchmark_prompt,
            extractor=MultipleChoiceAnswerExtractor(
                {"A", "B"},
                think_end_text=None,
            ),
            max_steps=2,
            temperature=0.0,
            max_candidate_tokens=1,
            cumulative_prob_threshold=1.0,
        )
        summary = runner.run([sample])
        self.assertEqual(summary.results[0].predicted_answer, "B")
        self.assertIsNone(summary.results[0].is_correct)
        self.assertEqual(summary.scored_samples, 0)

    def test_cli_builds_vbench_filter_config(self) -> None:
        args = build_argument_parser().parse_args(
            [
                "--model",
                "DEEPSEEK_R1_DISTILL_QWEN_1_5B",
                "--policy",
                "ZERO_SHOT",
                "--benchmark",
                "VBENCH",
                "--domain",
                "physics",
                "--type",
                "multiple_choice",
            ]
        )
        config, _ = build_pipeline_and_execution_options(args)
        self.assertEqual(config.benchmark_domain, "physics")
        self.assertEqual(config.benchmark_type, "multiple_choice")

    def test_existing_config_without_selection_fields_still_matches(self) -> None:
        args = build_argument_parser().parse_args(
            [
                "--model",
                "DEEPSEEK_R1_DISTILL_QWEN_1_5B",
                "--policy",
                "ZERO_SHOT",
                "--benchmark",
                "MED_QA",
            ]
        )
        config, _ = build_pipeline_and_execution_options(args)
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = ResultStore(Path(temporary_directory))
            store.save_or_validate_config(config)
            saved_config_path = Path(temporary_directory) / "config.json"
            saved_config = json.loads(saved_config_path.read_text(encoding="utf-8"))
            for key in (
                "benchmark_subset",
                "benchmark_split",
                "benchmark_domain",
                "benchmark_type",
            ):
                saved_config.pop(key)
            saved_config_path.write_text(
                json.dumps(saved_config),
                encoding="utf-8",
            )
            store.save_or_validate_config(config)

    def test_unlabeled_samples_do_not_dilute_accuracy(self) -> None:
        summary = aggregate_benchmark_summary(
            [
                _result("labeled", "A", "A"),
                _result("unlabeled", None, "B"),
            ]
        )
        self.assertEqual(summary.scored_samples, 1)
        self.assertEqual(summary.accuracy, 1.0)

    def test_submission_exports_keep_the_expected_formats(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = ResultStore(Path(temporary_directory))
            samples = [
                BenchmarkSample(
                    sample_id="internal-vbench-1",
                    question="Question",
                    options={},
                    answer_key=None,
                    submission_id=8138,
                )
            ]
            store.save_submission(
                BenchmarkName.VBENCH,
                samples,
                [_result("internal-vbench-1", None, "A")],
            )
            record = json.loads(
                (Path(temporary_directory) / "vbench_text_submission.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()[0]
            )
            self.assertEqual(record, {"id": 8138, "answer": "A"})
            metadata = json.loads(
                (Path(temporary_directory) / "submission_metadata.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(metadata["scope"], "TEXT_ONLY")
            self.assertFalse(metadata["full_vbench"])
            self.assertEqual(metadata["excluded_agent_rows"], 1000)
            self.assertEqual(metadata["generated_rows"], 1)

            samples[0] = BenchmarkSample(
                sample_id="internal-vmlu-1",
                question="Question",
                options=normalize_options(["A. one", "B. two"]),
                answer_key=None,
                submission_id="41-0001",
            )
            store.save_submission(
                BenchmarkName.VMLU,
                samples,
                [_result("internal-vmlu-1", None, "B")],
            )
            with (Path(temporary_directory) / "submission.csv").open(
                encoding="utf-8",
                newline="",
            ) as file:
                rows = list(csv.reader(file))
            self.assertEqual(rows, [["id", "answer"], ["41-0001", "B"]])

    def test_submission_export_requires_the_original_question_id(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = ResultStore(Path(temporary_directory))
            sample = BenchmarkSample(
                sample_id="1",
                question="Question",
                options={},
                answer_key=None,
            )
            with self.assertRaisesRegex(ValueError, "source question ID"):
                store.save_submission(
                    BenchmarkName.VBENCH,
                    [sample],
                    [_result("1", None, "answer")],
                )


if __name__ == "__main__":
    unittest.main()
