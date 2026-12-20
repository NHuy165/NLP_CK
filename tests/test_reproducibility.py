import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from src.benchmarks.core.benchmark_sample import BenchmarkSample
from src.evaluation.benchmark_summary import aggregate_benchmark_summary
from src.evaluation.rescore import rescore_sample_result
from src.evaluation.sample_result import SampleResult
from src.pipeline.config.modules.enums import (
    BenchmarkName,
    LatentStepperName,
    ModelName,
    PolicyName,
    StepperWrapperName,
)
from src.pipeline.config.modules.model_config import ModelConfig
from src.pipeline.config.modules.stepper_config import StepperConfig
from src.pipeline.config.pipeline_config import PipelineConfig
from src.pipeline.factories.benchmark_factory import build_answer_extractor
from src.pipeline.orchestration.benchmark_cache import BenchmarkCache
from src.pipeline.orchestration.experiment_orchestrator import ExperimentOrchestrator
from src.pipeline.orchestration.result_store import ResultStore
from src.pipeline.orchestration.run_naming import build_run_name


class _FakeBenchmarkCache:
    def __init__(self, samples: list[BenchmarkSample]) -> None:
        self.samples = samples
        self.requested_limits: list[int | None] = []

    def get_samples(self, benchmark_name, limit, selection):
        del benchmark_name, selection
        self.requested_limits.append(limit)
        return list(self.samples if limit is None else self.samples[:limit])

    def get_dataset_revision(self, benchmark_name, selection):
        del benchmark_name, selection
        return "dataset-revision-v1"


class _FakeModelCache:
    def __init__(self) -> None:
        self.load_calls = 0

    def get_or_load(self, config):
        del config
        self.load_calls += 1
        return object(), object()


class _FakeRunner:
    def __init__(self) -> None:
        self.batches: list[list[str]] = []

    def run(self, samples, on_sample_completed):
        self.batches.append([sample.sample_id for sample in samples])
        extractor = build_answer_extractor(BenchmarkName.MED_QA, "</think>")
        results = []
        for index, sample in enumerate(samples):
            predicted_letter = "B" if sample.sample_id == "s2" else "A"
            generated = (
                f"generation for {sample.sample_id}\n\\boxed{{{predicted_letter}}}"
            )
            result = SampleResult(
                sample_id=sample.sample_id,
                gold_answer=sample.answer_key,
                predicted_answer=None,
                is_correct=None,
                explicit_tokens=17,
                explicit_steps=4,
                latent_steps=3,
                latent_to_explicit_switches=2,
                explicit_to_latent_switches=1,
                avg_latent_entropy=0.25,
                avg_explicit_entropy=0.5,
                elapsed_seconds=1.25,
                generated_text=generated,
                answer_segment=generated,
                stop_reason="STOP",
            )
            result = rescore_sample_result(result, sample, extractor)
            results.append(result)
            on_sample_completed(result)
        return aggregate_benchmark_summary(results)


class _AlwaysBExtractor:
    def extract(self, answer_segment, sample=None):
        del answer_segment, sample
        return "B"

    def is_correct(self, predicted_answer, gold_answer):
        return predicted_answer == gold_answer

    def score(self, predicted_answer, gold_answer, sample=None):
        del sample
        return {"accuracy": float(self.is_correct(predicted_answer, gold_answer))}


class ReproducibilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.run_dir = Path(self.temporary_directory.name) / "run"
        self.config = PipelineConfig(
            model=ModelConfig(
                model_name=ModelName.DEEPSEEK_R1_DISTILL_QWEN_1_5B
            ),
            policy_name=PolicyName.ZERO_SHOT,
            stepper=StepperConfig(
                latent_stepper_name=LatentStepperName.NONE,
                wrapper_name=StepperWrapperName.NONE,
            ),
            benchmark_name=BenchmarkName.MED_QA,
        )
        self.samples = [
            BenchmarkSample(
                sample_id=f"s{index}",
                question=f"Question {index}?",
                options={"A": "first", "B": "second"},
                answer_key="A",
                context=f"Context {index}",
            )
            for index in range(1, 4)
        ]
        self.benchmark_cache = _FakeBenchmarkCache(self.samples)
        self.model_cache = _FakeModelCache()
        self.runner = _FakeRunner()
        self.orchestrator = ExperimentOrchestrator(
            model_cache=self.model_cache,
            benchmark_cache=self.benchmark_cache,
        )

        engine_patcher = patch(
            "src.pipeline.orchestration.experiment_orchestrator.build_inference_engine",
            return_value=object(),
        )
        engine_patcher.start()
        self.addCleanup(engine_patcher.stop)
        runner_patcher = patch(
            "src.pipeline.orchestration.experiment_orchestrator.build_benchmark_runner",
            return_value=self.runner,
        )
        runner_patcher.start()
        self.addCleanup(runner_patcher.stop)
        environment_patcher = patch(
            "src.pipeline.orchestration.manifest.collect_environment",
            return_value={
                "python": {"version": "3.12.0"},
                "os": {"system": "TestOS"},
                "cuda": {"available": False, "runtime_version": None},
                "gpus": [],
            },
        )
        environment_patcher.start()
        self.addCleanup(environment_patcher.stop)
        packages_patcher = patch(
            "src.pipeline.orchestration.manifest.collect_package_versions",
            return_value={"torch": "2.5.0", "transformers": "4.51.0"},
        )
        packages_patcher.start()
        self.addCleanup(packages_patcher.stop)

    def test_manifest_has_provenance_selection_and_per_sample_hashes(self) -> None:
        self.orchestrator.run(self.config, self.run_dir, limit=1)

        manifest = json.loads(
            (self.run_dir / "manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["schema_version"], 1)
        self.assertEqual(manifest["config"]["benchmark_name"], "MED_QA")
        self.assertEqual(len(manifest["config_fingerprint"]), 64)
        self.assertEqual(len(manifest["source_fingerprint"]), 64)
        self.assertIn("git_commit", manifest)
        self.assertIn("git_dirty", manifest)
        self.assertEqual(manifest["package_versions"]["torch"], "2.5.0")
        self.assertEqual(manifest["environment"]["python"]["version"], "3.12.0")
        self.assertIn("cuda", manifest["environment"])
        self.assertIn("gpus", manifest["environment"])
        self.assertEqual(len(manifest["model_revision"]), 40)
        self.assertEqual(manifest["dataset_revision"], "dataset-revision-v1")
        self.assertEqual(len(manifest["prompt_version"]), 64)
        self.assertEqual(len(manifest["evaluator_version"]), 64)
        self.assertEqual(manifest["selection"]["limit"], 1)
        self.assertEqual(manifest["selection"]["sample_ids"], ["s1"])
        self.assertEqual(set(manifest["input_hashes"]), {"s1"})
        self.assertEqual(len(manifest["input_hashes"]["s1"]), 64)

        legacy_name = build_run_name(self.config)
        self.assertEqual(build_run_name(self.config, None), legacy_name)
        self.assertNotEqual(build_run_name(self.config, "code-v2"), legacy_name)
        self.assertEqual(
            build_run_name(self.config, "code-v2"),
            build_run_name(self.config, "code-v2"),
        )

    def test_changed_gold_and_question_do_not_reuse_results(self) -> None:
        self.orchestrator.run(self.config, self.run_dir, limit=1)
        original_results = (self.run_dir / "results.jsonl").read_bytes()

        self.benchmark_cache.samples[0] = replace(
            self.benchmark_cache.samples[0], answer_key="B"
        )
        with self.assertRaisesRegex(ValueError, "gold|Input fingerprint"):
            self.orchestrator.run(self.config, self.run_dir, limit=1)
        self.assertEqual(self.model_cache.load_calls, 1)
        self.assertEqual((self.run_dir / "results.jsonl").read_bytes(), original_results)

        self.benchmark_cache.samples[0] = replace(
            self.benchmark_cache.samples[0],
            answer_key="A",
            question="A different question?",
        )
        with self.assertRaisesRegex(ValueError, "Input fingerprint mismatch"):
            self.orchestrator.run(self.config, self.run_dir, limit=1)
        self.assertEqual(self.model_cache.load_calls, 1)
        self.assertEqual((self.run_dir / "results.jsonl").read_bytes(), original_results)

    def test_changed_code_refuses_normal_resume(self) -> None:
        self.orchestrator.run(self.config, self.run_dir, limit=1)
        original_results = (self.run_dir / "results.jsonl").read_bytes()

        with patch(
            "src.pipeline.orchestration.manifest.compute_source_fingerprint",
            return_value="different-source-fingerprint",
        ):
            with self.assertRaisesRegex(ValueError, "Source code fingerprint changed"):
                self.orchestrator.run(self.config, self.run_dir, limit=1)

        self.assertEqual(self.model_cache.load_calls, 1)
        self.assertEqual((self.run_dir / "results.jsonl").read_bytes(), original_results)

    def test_changed_generation_dependency_refuses_normal_resume(self) -> None:
        self.orchestrator.run(self.config, self.run_dir, limit=1)
        with patch(
            "src.pipeline.orchestration.manifest.collect_package_versions",
            return_value={"torch": "9.9.9", "transformers": "4.56.2"},
        ):
            with self.assertRaisesRegex(ValueError, "dependency versions changed"):
                self.orchestrator.run(self.config, self.run_dir, limit=1)
        self.assertEqual(self.model_cache.load_calls, 1)

    def test_parser_change_requires_rescore_and_rescore_never_loads_model(self) -> None:
        self.orchestrator.run(self.config, self.run_dir, limit=1)
        store = ResultStore(self.run_dir)
        original = store.load_results()[0]
        self.assertEqual(original.predicted_answer, "A")
        self.assertTrue(original.is_correct)

        with (
            patch(
                "src.pipeline.orchestration.manifest.compute_evaluator_version",
                return_value="parser-v2",
            ),
            patch(
                "src.pipeline.orchestration.manifest.compute_source_fingerprint",
                return_value="source-with-parser-v2",
            ),
        ):
            with self.assertRaisesRegex(ValueError, "Evaluator implementation changed"):
                self.orchestrator.run(self.config, self.run_dir, limit=1)

            with patch(
                "src.pipeline.orchestration.experiment_orchestrator.build_answer_extractor",
                return_value=_AlwaysBExtractor(),
            ):
                summary = self.orchestrator.run(
                    self.config,
                    self.run_dir,
                    limit=1,
                    rescore_only=True,
                )

        self.assertEqual(self.model_cache.load_calls, 1)
        rescored = store.load_results()[0]
        self.assertEqual(rescored.predicted_answer, "B")
        self.assertFalse(rescored.is_correct)
        self.assertEqual(rescored.metric_scores, {"accuracy": 0.0})
        self.assertEqual(summary.correct_count, 0)
        self.assertEqual(rescored.generated_text, original.generated_text)
        self.assertEqual(rescored.answer_segment, original.answer_segment)
        self.assertEqual(rescored.explicit_tokens, original.explicit_tokens)
        self.assertEqual(rescored.explicit_steps, original.explicit_steps)
        self.assertEqual(rescored.latent_steps, original.latent_steps)
        self.assertEqual(
            rescored.latent_to_explicit_switches,
            original.latent_to_explicit_switches,
        )
        self.assertEqual(
            rescored.explicit_to_latent_switches,
            original.explicit_to_latent_switches,
        )
        self.assertEqual(rescored.elapsed_seconds, original.elapsed_seconds)
        self.assertEqual(rescored.stop_reason, original.stop_reason)

        manifest = json.loads(
            (self.run_dir / "manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["evaluator_version"], "parser-v2")
        self.assertNotEqual(
            manifest["source_fingerprint"], "source-with-parser-v2"
        )
        self.assertEqual(
            manifest["last_rescore"]["source_fingerprint"],
            "source-with-parser-v2",
        )

    def test_legacy_results_without_manifest_are_refused(self) -> None:
        self.run_dir.mkdir(parents=True)
        results_path = self.run_dir / "results.jsonl"
        results_path.write_text('{"sample_id": "legacy"}\n', encoding="utf-8")
        original_results = results_path.read_bytes()

        with self.assertRaisesRegex(ValueError, "Legacy.*manifest.json"):
            self.orchestrator.run(self.config, self.run_dir, limit=1)

        self.assertEqual(self.model_cache.load_calls, 0)
        self.assertEqual(results_path.read_bytes(), original_results)

    def test_shrinking_limit_rewrites_summary_for_current_scope(self) -> None:
        initial_summary = self.orchestrator.run(self.config, self.run_dir, limit=2)
        self.assertEqual(initial_summary.total_samples, 2)
        self.assertEqual(initial_summary.correct_count, 1)

        shrunk_summary = self.orchestrator.run(self.config, self.run_dir, limit=1)

        self.assertEqual(shrunk_summary.total_samples, 1)
        self.assertEqual(shrunk_summary.correct_count, 1)
        self.assertEqual(len(ResultStore(self.run_dir).load_results()), 2)
        saved_summary = json.loads(
            (self.run_dir / "summary.json").read_text(encoding="utf-8")
        )
        self.assertEqual(saved_summary["total_samples"], 1)
        self.assertEqual(saved_summary["scored_samples"], 1)
        self.assertEqual(saved_summary["selection"]["limit"], 1)
        self.assertEqual(saved_summary["selection"]["sample_ids"], ["s1"])
        self.assertEqual(self.model_cache.load_calls, 1)

    def test_increasing_limit_validates_prefix_and_generates_only_new_samples(self) -> None:
        self.orchestrator.run(self.config, self.run_dir, limit=1)
        first_result = ResultStore(self.run_dir).load_results()[0]

        summary = self.orchestrator.run(self.config, self.run_dir, limit=3)

        self.assertEqual(self.runner.batches, [["s1"], ["s2", "s3"]])
        self.assertEqual(self.model_cache.load_calls, 2)
        self.assertEqual(summary.total_samples, 3)
        results = ResultStore(self.run_dir).load_results()
        self.assertEqual([result.sample_id for result in results], ["s1", "s2", "s3"])
        self.assertEqual(results[0], first_result)
        saved_summary = json.loads(
            (self.run_dir / "summary.json").read_text(encoding="utf-8")
        )
        self.assertEqual(saved_summary["selection"]["sample_ids"], ["s1", "s2", "s3"])

    def test_partial_final_jsonl_is_reported_without_modifying_data(self) -> None:
        self.orchestrator.run(self.config, self.run_dir, limit=1)
        results_path = self.run_dir / "results.jsonl"
        with results_path.open("ab") as file:
            file.write(b'{"sample_id":"interrupted"')
        damaged_results = results_path.read_bytes()

        with self.assertRaisesRegex(ValueError, "Partial final JSONL record"):
            self.orchestrator.run(self.config, self.run_dir, limit=1)

        self.assertEqual(results_path.read_bytes(), damaged_results)
        self.assertEqual(self.model_cache.load_calls, 1)

    def test_non_positive_limits_are_value_errors(self) -> None:
        for limit in (0, -1):
            with self.subTest(limit=limit):
                with self.assertRaisesRegex(ValueError, "at least 1"):
                    self.orchestrator.run(self.config, self.run_dir, limit=limit)
        with self.assertRaisesRegex(ValueError, "at least 1"):
            BenchmarkCache(None).get_samples(BenchmarkName.MED_QA, limit=0)
        self.assertEqual(self.model_cache.load_calls, 0)


if __name__ == "__main__":
    unittest.main()
