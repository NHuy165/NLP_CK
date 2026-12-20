import unittest

from src.pipeline.cli.argument_parser import build_argument_parser
from src.pipeline.cli.config_builder import build_pipeline_and_execution_options
from src.pipeline.config.modules.enums import (
    ImplementationProfile,
    LatentStepperName,
    PromptMode,
    StepperWrapperName,
)


class CliConfigurationTests(unittest.TestCase):
    def parse(self, *arguments: str):
        return build_argument_parser().parse_args(
            [
                "--model",
                "DEEPSEEK_R1_DISTILL_QWEN_1_5B",
                "--benchmark",
                "VI_GSM8K",
                *arguments,
            ]
        )

    def test_paper_and_official_profiles_and_sampling_flags(self) -> None:
        args = self.parse(
            "--policy",
            "SELAR",
            "--stepper",
            "soft-thinking",
            "--implementation-profile",
            "official-source",
            "--prompt-mode",
            "cot",
            "--temperature",
            "0.7",
            "--max-candidate-tokens",
            "25",
            "--cumulative-prob-threshold",
            "0.9",
            "--min-p",
            "0.01",
            "--no-deterministic",
            "--rescore-only",
            "--limit",
            "2",
        )
        config, options = build_pipeline_and_execution_options(args)
        self.assertEqual(
            config.implementation_profile, ImplementationProfile.OFFICIAL_SOURCE
        )
        self.assertEqual(config.prompt_mode, PromptMode.COT)
        self.assertFalse(config.forced_answer.enabled)
        self.assertFalse(config.generation.deterministic)
        self.assertEqual(config.generation.min_p, 0.01)
        self.assertEqual(config.selar.generation_temperature, 0.7)
        self.assertEqual(config.selar.generation_top_k, 25)
        self.assertEqual(config.selar.generation_top_p, 0.9)
        self.assertEqual(config.selar.generation_min_p, 0.01)
        self.assertEqual(
            config.stepper.wrapper_name, StepperWrapperName.CONTRASTIVE_REGULARIZATION
        )
        self.assertEqual(len(config.model.model_revision), 40)
        self.assertTrue(options.rescore_only)
        self.assertEqual(options.limit, 2)

    def test_zero_shot_and_budget_override(self) -> None:
        args = self.parse(
            "--policy",
            "ZERO_SHOT",
            "--budget-forced-answer",
            "--forced-answer-token-limit",
            "16",
            "--implementation-profile",
            "paper",
        )
        config, _ = build_pipeline_and_execution_options(args)
        self.assertTrue(config.forced_answer.enabled)
        self.assertEqual(config.forced_answer.token_limit, 16)
        self.assertEqual(
            config.stepper.latent_stepper_name, LatentStepperName.NONE
        )

    def test_noncanonical_wrapper_requires_explicit_ablation(self) -> None:
        with self.assertRaisesRegex(ValueError, "allow-ablation"):
            build_pipeline_and_execution_options(
                self.parse(
                    "--policy",
                    "SELAR",
                    "--stepper",
                    "soft-thinking",
                    "--wrapper",
                    "none",
                )
            )
        config, _ = build_pipeline_and_execution_options(
            self.parse(
                "--policy",
                "SELAR",
                "--stepper",
                "soft-thinking",
                "--wrapper",
                "none",
                "--allow-ablation",
            )
        )
        self.assertTrue(config.allow_ablation)

    def test_invalid_limit_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least 1"):
            build_pipeline_and_execution_options(
                self.parse("--policy", "ZERO_SHOT", "--limit", "0")
            )


if __name__ == "__main__":
    unittest.main()
