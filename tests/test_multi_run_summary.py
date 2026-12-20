import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from src.evaluation.benchmark_summary import aggregate_benchmark_summary
from src.evaluation.multi_run_summary import (
    aggregate_multi_run_summaries,
    load_run_results,
    mean_and_std,
    paired_bootstrap_accuracy_difference,
    summarize_run_directories,
)
from src.evaluation.sample_result import SampleResult


def result(sample_id: str, correct: bool, f1: float | None = None) -> SampleResult:
    return SampleResult(
        sample_id=sample_id,
        gold_answer="gold",
        predicted_answer="gold" if correct else "wrong",
        is_correct=correct,
        explicit_tokens=0,
        explicit_steps=0,
        latent_steps=0,
        latent_to_explicit_switches=0,
        explicit_to_latent_switches=0,
        avg_latent_entropy=0.0,
        avg_explicit_entropy=0.0,
        elapsed_seconds=0.0,
        generated_text="",
        metric_scores={} if f1 is None else {"f1": f1},
    )


class MultiRunSummaryTests(unittest.TestCase):
    def test_mean_and_sample_std_across_seeds(self) -> None:
        statistics = mean_and_std([0.0, 0.5, 1.0])
        self.assertEqual(statistics.mean, 0.5)
        self.assertEqual(statistics.std, 0.5)
        self.assertEqual(mean_and_std([0.25]).std, 0.0)

        summaries = [
            aggregate_benchmark_summary(
                [result(str(index), bool(value), value)]
                if value != 0.5
                else [
                    result(f"{index}-correct", True, value),
                    result(f"{index}-wrong", False, value),
                ]
            )
            for index, value in enumerate((0.0, 0.5, 1.0))
        ]
        multi_run = aggregate_multi_run_summaries(summaries)
        self.assertEqual(multi_run.run_count, 3)
        self.assertEqual(multi_run.accuracy.mean, 0.5)
        self.assertEqual(multi_run.accuracy.std, 0.5)
        self.assertEqual(multi_run.metrics["f1"].mean, 0.5)
        self.assertEqual(multi_run.metrics["f1"].std, 0.5)

    def test_missing_metric_in_one_seed_is_rejected(self) -> None:
        summaries = [
            aggregate_benchmark_summary([result("a", True, 1.0)]),
            aggregate_benchmark_summary([result("a", True)]),
        ]
        with self.assertRaisesRegex(ValueError, "every run"):
            aggregate_multi_run_summaries(summaries)

    def test_manifest_backed_directories_are_aggregated(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            run_dirs = []
            for seed, correct in ((42, True), (43, False)):
                directory = root / f"run-{seed}"
                directory.mkdir()
                (directory / "manifest.json").write_text(
                    json.dumps(
                        {
                            "config": {"generation": {"seed": seed}},
                            "config_fingerprint": f"config-{seed}",
                            "evaluator_version": "eval-v1",
                        }
                    ),
                    encoding="utf-8",
                )
                (directory / "results.jsonl").write_text(
                    json.dumps(asdict(result("a", correct))) + "\n",
                    encoding="utf-8",
                )
                run_dirs.append(directory)
            report = summarize_run_directories(run_dirs)
            self.assertEqual(report["run_count"], 2)
            self.assertEqual(report["metrics"]["accuracy"]["mean"], 0.5)
            self.assertEqual(len(load_run_results(run_dirs[0])), 1)
            with self.assertRaisesRegex(ValueError, "manifest.json"):
                load_run_results(root / "missing")

            incompatible = root / "incompatible"
            incompatible.mkdir()
            (incompatible / "manifest.json").write_text(
                json.dumps(
                    {
                        "config": {
                            "policy_name": "SELAR",
                            "generation": {"seed": 44},
                        },
                        "evaluator_version": "eval-v1",
                    }
                ),
                encoding="utf-8",
            )
            (incompatible / "results.jsonl").write_text(
                json.dumps(asdict(result("a", True))) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "identical model"):
                summarize_run_directories([run_dirs[0], incompatible])


class PairedBootstrapTests(unittest.TestCase):
    def test_paired_bootstrap_difference_and_ci_are_deterministic(self) -> None:
        baseline = [
            result("a", True),
            result("b", False),
            result("c", False),
            result("d", False),
        ]
        candidate = [
            result("a", True),
            result("b", True),
            result("c", False),
            result("d", False),
        ]
        first = paired_bootstrap_accuracy_difference(
            baseline,
            candidate,
            bootstrap_samples=500,
            seed=123,
        )
        second = paired_bootstrap_accuracy_difference(
            baseline,
            list(reversed(candidate)),
            bootstrap_samples=500,
            seed=123,
        )
        self.assertEqual(first, second)
        self.assertEqual(first.observed_difference, 0.25)
        self.assertEqual(first.sample_count, 4)
        self.assertLessEqual(first.ci_lower, first.observed_difference)
        self.assertGreaterEqual(first.ci_upper, first.observed_difference)

    def test_paired_bootstrap_rejects_unpaired_samples(self) -> None:
        with self.assertRaisesRegex(ValueError, "identical sample IDs"):
            paired_bootstrap_accuracy_difference(
                [result("a", True)],
                [result("b", True)],
                bootstrap_samples=10,
            )


if __name__ == "__main__":
    unittest.main()
