import math
import unittest

import torch
from torch import nn

from src.data_payload.torch_data_payload import TorchDataPayload
from src.domain.data_structures.generation_input import GenerationInput
from src.domain.data_structures.step_action import StepAction
from src.domain.data_structures.step_state import StepState
from src.domain.data_structures.thinking_mode import ThinkingMode
from src.domain.logic.inference_engine import InferenceEngine
from src.outbound_adapters.data_ops.torch_data_ops import TorchDataOps
from src.outbound_adapters.models.huggingface_causal_lm_base import (
    HuggingFaceCausalLMBase,
)
from src.outbound_adapters.switching_policies.cross_thinking_policy import (
    CrossThinkingPolicy,
    resolve_cross_trigger_token_ids,
    resolve_cross_trigger_token_sequences,
)
from src.pipeline.cli.argument_parser import build_argument_parser
from src.pipeline.cli.config_builder import build_pipeline_and_execution_options
from src.pipeline.config.modules.cross_thinking_policy_config import (
    CrossThinkingPolicyConfig,
)
from src.pipeline.config.modules.enums import (
    CrossTriggerPreset,
    ImplementationProfile,
    LatentStepperName,
    StepperWrapperName,
)
from src.pipeline.factories.engine_factory import build_inference_engine


def payload(values: list[float]) -> TorchDataPayload:
    return TorchDataPayload(torch.tensor(values, dtype=torch.float32))


def state(
    *,
    step: int,
    mode: ThinkingMode | None,
    last_token_id: int | None,
    logits: list[float] | None = None,
    recent_explicit_token_ids: tuple[int, ...] = (),
) -> StepState:
    values = logits or [0.0, 0.0]
    return StepState(
        step=step,
        max_steps=64,
        logits=payload(values),
        entropy=0.0,
        most_probable_token_id=0,
        current_mode=mode,
        is_mode_switched=False,
        dwell_steps=0,
        last_token_id=last_token_id,
        recent_explicit_token_ids=recent_explicit_token_ids,
    )


class PreviewStepper:
    def __init__(self, vector: list[float]) -> None:
        self.vector = vector
        self.calls = 0

    def reset(self) -> None:
        pass

    def compute_next_embed(self, step_state: StepState) -> TorchDataPayload:
        del step_state
        self.calls += 1
        return payload(self.vector)


def projector(embedding: TorchDataPayload) -> TorchDataPayload:
    # Two vocabulary logits for a compact policy-level KL test.
    return embedding


class CrossTriggerResolutionTests(unittest.TestCase):
    def test_vocab_variants_match_whole_words_only(self) -> None:
        class Tokenizer:
            @staticmethod
            def get_vocab():
                return {
                    "Ġwait": 10,
                    "wait": 11,
                    "ĠHowever": 12,
                    "Ġwaiting": 13,
                    "also": 14,
                    "Ġalso": 15,
                    "however,": 16,
                }

        class Model:
            tokenizer = Tokenizer()

        ids = resolve_cross_trigger_token_ids(Model(), ("wait", "however", "also"))
        self.assertEqual(ids, frozenset({10, 11, 12, 14, 15, 16}))
        self.assertEqual(resolve_cross_trigger_token_ids(Model(), ()), frozenset())

    def test_vietnamese_phrase_resolves_to_multiple_token_sequences(self) -> None:
        class Tokenizer:
            @staticmethod
            def get_vocab():
                return {
                    "▁tuy": 20,
                    "▁nhiên": 21,
                    "tuy": 22,
                    "nhiên": 23,
                    "nhưng": 24,
                    "nhưng,": 25,
                    "Ġhowever": 26,
                }

        class Model:
            tokenizer = Tokenizer()

            @staticmethod
            def encode_plain_tokens(text):
                mapping = {
                    "tuy nhiên": [20, 21],
                    "Tuy nhiên": [22, 21],
                    "TUY NHIÊN": [20, 23],
                    " tuy nhiên": [20, 21],
                    " tuy nhiên".capitalize(): [22, 21],
                    "however": [26],
                    "However": [26],
                    "HOWEVER": [26],
                    " however": [26],
                    " however".capitalize(): [26],
                    "nhưng": [24],
                    "Nhưng": [24],
                    "NHƯNG": [24],
                    " nhưng": [24],
                    " nhưng".capitalize(): [24],
                }
                return mapping.get(text, [999])

            @staticmethod
            def decode(ids):
                mapping = {
                    (20, 21): "tuy nhiên",
                    (22, 21): "Tuy nhiên",
                    (20, 23): "TUY NHIÊN",
                    (24,): "nhưng",
                    (26,): "however",
                }
                return mapping.get(tuple(ids), "không khớp")

        sequences = resolve_cross_trigger_token_sequences(
            Model(),
            ("tuy nhiên", "nhưng", "however"),
        )
        self.assertIn((20, 21), sequences)
        self.assertIn((22, 21), sequences)
        self.assertIn((20, 23), sequences)
        self.assertIn((24,), sequences)
        self.assertIn((26,), sequences)
        self.assertNotIn((20,), sequences)

    def test_unicode_nfc_normalization_matches_decomposed_vietnamese(self) -> None:
        decomposed = "tuy nhie\u0302n"
        config = CrossThinkingPolicyConfig(
            trigger_preset=CrossTriggerPreset.VI,
            trigger_keywords=(decomposed,),
        )
        self.assertIn("tuy nhiên", config.effective_trigger_keywords())


class CrossTriggerPresetTests(unittest.TestCase):
    def test_default_preset_is_bilingual_with_vietnamese_and_english(self) -> None:
        config = CrossThinkingPolicyConfig()
        self.assertEqual(config.trigger_preset, CrossTriggerPreset.BILINGUAL)
        keywords = config.effective_trigger_keywords()
        self.assertIn("tuy nhiên", keywords)
        self.assertIn("do đó", keywords)
        self.assertIn("however", keywords)
        self.assertIn("wait", keywords)

    def test_preset_and_custom_phrase_are_combined(self) -> None:
        config = CrossThinkingPolicyConfig(
            trigger_preset=CrossTriggerPreset.VI,
            trigger_keywords=("  Khoan   đã ", "custom phrase"),
        )
        keywords = config.effective_trigger_keywords()
        self.assertIn("tuy nhiên", keywords)
        self.assertIn("khoan đã", keywords)
        self.assertIn("custom phrase", keywords)
        self.assertNotIn("however", keywords)

        disabled = CrossThinkingPolicyConfig(
            trigger_preset=CrossTriggerPreset.NONE,
            trigger_keywords=("only",),
        )
        self.assertEqual(disabled.effective_trigger_keywords(), ("only",))


class CategoricalKLTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ops = TorchDataOps(device="cpu", prob_dtype=torch.float32)

    def test_kl_matches_closed_form_and_is_zero_for_identical_distributions(self) -> None:
        self.assertAlmostEqual(
            self.ops.compute_categorical_kl(
                payload([0.0, 0.0]),
                payload([0.0, 0.0]),
                temperature=1.0,
            ),
            0.0,
            places=7,
        )
        p = payload([math.log(0.5), math.log(0.5)])
        q = payload([math.log(0.9), math.log(0.1)])
        expected = 0.5 * math.log(0.5 / 0.9) + 0.5 * math.log(0.5 / 0.1)
        self.assertAlmostEqual(
            self.ops.compute_categorical_kl(p, q, temperature=1.0),
            expected,
            places=6,
        )

    def test_kl_rejects_shape_and_temperature_errors(self) -> None:
        with self.assertRaisesRegex(ValueError, "same shape"):
            self.ops.compute_categorical_kl(payload([0.0]), payload([0.0, 1.0]), 1.0)
        with self.assertRaisesRegex(ValueError, "positive"):
            self.ops.compute_categorical_kl(payload([0.0]), payload([0.0]), 0.0)


class CrossThinkingPolicyTests(unittest.TestCase):
    def make_policy(
        self,
        *,
        preview_vector: list[float] | None = None,
        min_latent_steps: int = 1,
        max_latent_steps: int | None = None,
        forced_ids: list[int] | None = None,
    ) -> tuple[CrossThinkingPolicy, PreviewStepper]:
        preview = PreviewStepper(preview_vector or [1.0, 0.0])
        policy = CrossThinkingPolicy(
            data_ops=TorchDataOps(device="cpu", prob_dtype=torch.float32),
            preview_stepper=preview,
            vocab_projector=projector,
            trigger_token_ids=[5],
            think_end_token_id=9,
            forced_answer_inject_token_ids=forced_ids or [],
            forced_answer_token_limit=2,
            embedding_kl_threshold=0.1,
            embedding_kl_temperature=1.0,
            min_latent_steps=min_latent_steps,
            max_latent_steps=max_latent_steps,
        )
        return policy, preview

    def test_starts_explicit_and_switches_latent_after_trigger_token(self) -> None:
        policy, _ = self.make_policy()
        first = policy.decide(state(step=1, mode=None, last_token_id=None))
        self.assertEqual(first.mode, ThinkingMode.EXPLICIT)
        self.assertEqual(first.action, StepAction.SAMPLE_TOKEN)

        ordinary = policy.decide(state(step=2, mode=ThinkingMode.EXPLICIT, last_token_id=2))
        self.assertEqual(ordinary.mode, ThinkingMode.EXPLICIT)

        trigger = policy.decide(state(step=3, mode=ThinkingMode.EXPLICIT, last_token_id=5))
        self.assertEqual(trigger.mode, ThinkingMode.LATENT)
        self.assertEqual(trigger.action, StepAction.RUN_LATENT_STEPPER)
        self.assertEqual(trigger.metadata["transition_reason"], "CROSS_TRIGGER_TOKEN")

    def test_multi_token_phrase_matches_only_as_suffix(self) -> None:
        preview = PreviewStepper([1.0, 0.0])
        policy = CrossThinkingPolicy(
            data_ops=TorchDataOps(device="cpu", prob_dtype=torch.float32),
            preview_stepper=preview,
            vocab_projector=projector,
            trigger_token_sequences=[(10, 20)],
            think_end_token_id=9,
            forced_answer_inject_token_ids=[],
            forced_answer_token_limit=2,
            embedding_kl_threshold=0.1,
            embedding_kl_temperature=1.0,
        )
        partial = policy.decide(
            state(
                step=2,
                mode=ThinkingMode.EXPLICIT,
                last_token_id=10,
                recent_explicit_token_ids=(10,),
            )
        )
        self.assertEqual(partial.mode, ThinkingMode.EXPLICIT)
        unrelated = policy.decide(
            state(
                step=3,
                mode=ThinkingMode.EXPLICIT,
                last_token_id=20,
                recent_explicit_token_ids=(10, 30, 20),
            )
        )
        self.assertEqual(unrelated.mode, ThinkingMode.EXPLICIT)
        matched = policy.decide(
            state(
                step=4,
                mode=ThinkingMode.EXPLICIT,
                last_token_id=20,
                recent_explicit_token_ids=(5, 10, 20),
            )
        )
        self.assertEqual(matched.mode, ThinkingMode.LATENT)
        self.assertEqual(matched.metadata["transition_reason"], "CROSS_TRIGGER_TOKEN")
        self.assertEqual(policy.trigger_hit_count, 1)

    def test_low_kl_switches_to_explicit_and_high_kl_remains_latent(self) -> None:
        low_policy, _ = self.make_policy(preview_vector=[1.0, 0.0])
        low_policy.decide(state(step=2, mode=ThinkingMode.EXPLICIT, last_token_id=5))
        low_policy.observe_latent_embedding(payload([1.0, 0.0]))
        low_exit = low_policy.decide(state(step=3, mode=ThinkingMode.LATENT, last_token_id=5))
        self.assertEqual(low_exit.mode, ThinkingMode.EXPLICIT)
        self.assertEqual(low_exit.action, StepAction.SAMPLE_TOKEN)
        self.assertIsNotNone(low_policy.last_kl_divergence)
        self.assertAlmostEqual(low_policy.last_kl_divergence, 0.0, places=7)
        self.assertEqual(
            low_exit.metadata["transition_reason"],
            "CROSS_EMBEDDING_KL_BELOW_THRESHOLD",
        )

        high_policy, _ = self.make_policy(preview_vector=[0.0, 1.0])
        high_policy.decide(state(step=2, mode=ThinkingMode.EXPLICIT, last_token_id=5))
        high_policy.observe_latent_embedding(payload([1.0, 0.0]))
        high_decision = high_policy.decide(
            state(step=3, mode=ThinkingMode.LATENT, last_token_id=5)
        )
        self.assertEqual(high_decision.mode, ThinkingMode.LATENT)
        self.assertEqual(high_decision.action, StepAction.RUN_LATENT_STEPPER)
        self.assertGreater(high_policy.last_kl_divergence or 0.0, 0.1)

    def test_min_and_max_latent_dwell(self) -> None:
        policy, _ = self.make_policy(
            preview_vector=[1.0, 0.0],
            min_latent_steps=2,
        )
        policy.decide(state(step=2, mode=ThinkingMode.EXPLICIT, last_token_id=5))
        policy.observe_latent_embedding(payload([1.0, 0.0]))
        still_latent = policy.decide(state(step=3, mode=ThinkingMode.LATENT, last_token_id=5))
        self.assertEqual(still_latent.mode, ThinkingMode.LATENT)

        policy.observe_latent_embedding(payload([1.0, 0.0]))
        now_explicit = policy.decide(state(step=4, mode=ThinkingMode.LATENT, last_token_id=5))
        self.assertEqual(now_explicit.mode, ThinkingMode.EXPLICIT)

        capped, _ = self.make_policy(
            preview_vector=[0.0, 1.0],
            max_latent_steps=2,
        )
        capped.decide(state(step=2, mode=ThinkingMode.EXPLICIT, last_token_id=5))
        capped.observe_latent_embedding(payload([1.0, 0.0]))
        self.assertEqual(
            capped.decide(state(step=3, mode=ThinkingMode.LATENT, last_token_id=5)).mode,
            ThinkingMode.LATENT,
        )
        capped.observe_latent_embedding(payload([1.0, 0.0]))
        max_exit = capped.decide(state(step=4, mode=ThinkingMode.LATENT, last_token_id=5))
        self.assertEqual(max_exit.mode, ThinkingMode.EXPLICIT)
        self.assertEqual(
            max_exit.metadata["transition_reason"], "CROSS_MAX_LATENT_STEPS"
        )

    def test_natural_think_end_locks_explicit_for_answer(self) -> None:
        policy, _ = self.make_policy()
        policy.decide(state(step=2, mode=ThinkingMode.EXPLICIT, last_token_id=5))
        policy.observe_latent_embedding(payload([1.0, 0.0]))
        policy.decide(state(step=3, mode=ThinkingMode.LATENT, last_token_id=5))
        # Think-end token is observed in explicit mode, so no latent trigger fires.
        decision = policy.decide(
            state(step=4, mode=ThinkingMode.EXPLICIT, last_token_id=9)
        )
        self.assertEqual(decision.mode, ThinkingMode.EXPLICIT)
        after_end = policy.decide(
            state(step=5, mode=ThinkingMode.EXPLICIT, last_token_id=5)
        )
        self.assertEqual(after_end.mode, ThinkingMode.EXPLICIT)
        self.assertEqual(after_end.action, StepAction.SAMPLE_TOKEN)

    def test_forced_answer_budget_is_opt_in_and_has_limit_metadata(self) -> None:
        policy, _ = self.make_policy(forced_ids=[7])
        decision = policy.decide(
            state(step=62, mode=ThinkingMode.EXPLICIT, last_token_id=2)
        )
        self.assertEqual(decision.action, StepAction.INJECT_TOKENS)
        self.assertEqual(decision.inject_token_ids, [7])
        self.assertEqual(decision.metadata["answer_token_limit"], 2)


class CrossThinkingEngineAndModelTests(unittest.TestCase):
    class Model:
        def __init__(self) -> None:
            self.forward_embed_calls = 0

        def encode(self, text):
            return TorchDataPayload(torch.tensor([[0]], dtype=torch.long))

        def decode(self, token_ids):
            return " ".join(str(token_id) for token_id in token_ids)

        def embed_tokens(self, token_ids):
            ids = token_ids.as_tensor()
            return TorchDataPayload(torch.ones(*ids.shape, 2, dtype=torch.float32))

        def forward_tokens(self, token_ids, past_context=None):
            del token_ids, past_context
            return payload([0.0, 1.0]), TorchDataPayload(torch.tensor([0]))

        def forward_embeds(self, token_embeds, past_context=None):
            del token_embeds, past_context
            self.forward_embed_calls += 1
            return payload([0.0, 1.0]), TorchDataPayload(torch.tensor([0]))

        def is_stop_token(self, token_id):
            return token_id == 99

    def test_engine_observes_actual_latent_input_embedding(self) -> None:
        class ActualStepper:
            def __init__(self) -> None:
                self.last_representative_token_id = None

            def reset(self) -> None:
                self.last_representative_token_id = None

            def compute_next_embed(self, step_state):
                step_state.latent_representative_token_id = None
                return payload([1.0, 0.0])

        policy = CrossThinkingPolicy(
            data_ops=TorchDataOps(device="cpu", prob_dtype=torch.float32),
            preview_stepper=PreviewStepper([1.0, 0.0]),
            vocab_projector=projector,
            trigger_token_ids=[1],
            think_end_token_id=2,
            forced_answer_inject_token_ids=[],
            forced_answer_token_limit=2,
            embedding_kl_threshold=0.1,
            embedding_kl_temperature=1.0,
        )
        engine = InferenceEngine(
            model=self.Model(),
            data_ops=TorchDataOps(device="cpu", prob_dtype=torch.float32),
            policy=policy,
            latent_stepper=ActualStepper(),
            think_end_text="</think>",
        )
        output = engine.generate(
            GenerationInput(
                prompt="q",
                max_steps=3,
                temperature=0.0,
                max_candidate_tokens=1,
                cumulative_prob_threshold=1.0,
            )
        )
        # step 1: explicit token 1 -> trigger; step 2: latent soft input;
        # step 3: KL=0 exits to explicit and samples token 1.
        self.assertEqual(output.explicit_tokens, 2)
        self.assertEqual(output.latent_steps, 1)
        self.assertEqual(output.explicit_to_latent_switches, 1)
        self.assertEqual(output.latent_to_explicit_switches, 1)
        self.assertIsNotNone(policy.last_kl_divergence)
        self.assertAlmostEqual(policy.last_kl_divergence, 0.0, places=7)

    def test_phrase_buffer_resets_across_latent_block(self) -> None:
        class SequenceModel(self.Model):
            def __init__(self) -> None:
                super().__init__()
                self.token_call_index = 0
                self.token_sequence = [1, 2, 3, 1, 2, 3]

            @staticmethod
            def logits_for(token_id: int):
                logits = [-10.0, -10.0, -10.0, -10.0, -10.0]
                logits[token_id] = 10.0
                return payload(logits)

            def forward_tokens(self, token_ids, past_context=None):
                del token_ids, past_context
                token_id = self.token_sequence[
                    min(self.token_call_index, len(self.token_sequence) - 1)
                ]
                self.token_call_index += 1
                return self.logits_for(token_id), TorchDataPayload(torch.tensor([0]))

            def forward_embeds(self, token_embeds, past_context=None):
                del token_embeds, past_context
                self.forward_embed_calls += 1
                return self.logits_for(3), TorchDataPayload(torch.tensor([0]))

        class ActualStepper:
            def __init__(self) -> None:
                self.last_representative_token_id = None

            def reset(self) -> None:
                self.last_representative_token_id = None

            def compute_next_embed(self, step_state):
                step_state.latent_representative_token_id = None
                return payload([1.0, 0.0])

        policy = CrossThinkingPolicy(
            data_ops=TorchDataOps(device="cpu", prob_dtype=torch.float32),
            preview_stepper=PreviewStepper([1.0, 0.0]),
            vocab_projector=projector,
            trigger_token_sequences=[(1, 2), (2, 3)],
            think_end_token_id=9,
            forced_answer_inject_token_ids=[],
            forced_answer_token_limit=2,
            embedding_kl_threshold=0.1,
            embedding_kl_temperature=1.0,
        )
        engine = InferenceEngine(
            model=SequenceModel(),
            data_ops=TorchDataOps(device="cpu", prob_dtype=torch.float32),
            policy=policy,
            latent_stepper=ActualStepper(),
            think_end_text="</think>",
        )
        output = engine.generate(
            GenerationInput(
                prompt="q",
                max_steps=5,
                temperature=0.0,
                max_candidate_tokens=1,
                cumulative_prob_threshold=1.0,
            )
        )
        self.assertEqual(output.explicit_to_latent_switches, 1)
        self.assertEqual(output.latent_to_explicit_switches, 1)
        self.assertEqual(output.latent_steps, 1)
        self.assertEqual(policy.trigger_hit_count, 1)

    def test_cosine_vocabulary_projection(self) -> None:
        class DummyModel(HuggingFaceCausalLMBase):
            def __init__(self) -> None:
                pass

            def encode(self, text):
                del text
                return TorchDataPayload(torch.tensor([[0]], dtype=torch.long))

        model = DummyModel()
        embeddings = nn.Embedding(3, 2)
        with torch.no_grad():
            embeddings.weight.copy_(
                torch.tensor(
                    [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]],
                    dtype=torch.float32,
                )
            )
        model.input_embeddings = embeddings
        model.input_device = embeddings.weight.device
        model._embedding_token_inv_norm = None
        projection = model.project_embedding_to_vocabulary(
            TorchDataPayload(torch.tensor([[[1.0, 0.0]]]))
        )
        torch.testing.assert_close(
            projection.as_tensor(),
            torch.tensor([1.0, 0.0, -1.0]),
        )


class CrossThinkingCliTests(unittest.TestCase):
    def test_cli_builds_cross_thinking_policy_and_parameters(self) -> None:
        args = build_argument_parser().parse_args(
            [
                "--model",
                "DEEPSEEK_R1_DISTILL_QWEN_1_5B",
                "--policy",
                "cross-thinking",
                "--stepper",
                "soft-thinking",
                "--benchmark",
                "VI_GSM8K",
                "--implementation-profile",
                "paper",
                "--cross-kl-threshold",
                "0.2",
                "--cross-kl-temperature",
                "0.1",
                "--cross-min-latent-steps",
                "2",
                "--cross-max-latent-steps",
                "8",
                "--cross-trigger-keywords",
                "wait, however,Thus",
            ]
        )
        config, _ = build_pipeline_and_execution_options(args)
        self.assertEqual(config.cross_thinking.embedding_kl_threshold, 0.2)
        self.assertEqual(config.cross_thinking.embedding_kl_temperature, 0.1)
        self.assertEqual(config.cross_thinking.min_latent_steps, 2)
        self.assertEqual(config.cross_thinking.max_latent_steps, 8)
        self.assertEqual(
            config.cross_thinking.trigger_keywords,
            ("wait", "however", "thus"),
        )
        self.assertEqual(
            config.cross_thinking.trigger_preset,
            CrossTriggerPreset.BILINGUAL,
        )
        effective_keywords = config.cross_thinking.effective_trigger_keywords()
        self.assertIn("tuy nhiên", effective_keywords)
        self.assertIn("wait", effective_keywords)
        self.assertEqual(
            config.stepper.wrapper_name, StepperWrapperName.NONE
        )
        self.assertEqual(
            config.stepper.latent_stepper_name,
            LatentStepperName.SOFT_THINKING,
        )
        self.assertEqual(
            config.implementation_profile, ImplementationProfile.PAPER
        )

        class FakeModel:
            def get_vocab(self):
                return None

            tokenizer = None

            def encode_plain_tokens(self, text):
                if text == "</think>":
                    return [2]
                if text.strip().casefold() in config.cross_thinking.trigger_keywords:
                    return [9]
                return [0]

            def decode(self, token_ids):
                return "wait" if token_ids == [9] else str(token_ids)

            def embed_tokens(self, ids):
                tensor = ids.as_tensor()
                return TorchDataPayload(
                    torch.zeros(*tensor.shape, 2)
                    if tensor.ndim == 2
                    else torch.zeros(tensor.shape[0], 2)
                )

            def project_embedding_to_vocabulary(self, embedding):
                return embedding

        engine = build_inference_engine(
            FakeModel(),
            TorchDataOps(device="cpu", prob_dtype=torch.float32),
            config,
        )
        self.assertIsInstance(engine.policy, CrossThinkingPolicy)
        self.assertIn(9, engine.policy.trigger_token_ids)

    def test_cli_supports_vietnamese_preset_and_custom_phrase(self) -> None:
        args = build_argument_parser().parse_args(
            [
                "--model",
                "DEEPSEEK_R1_DISTILL_QWEN_1_5B",
                "--policy",
                "cross-thinking",
                "--stepper",
                "soft-thinking",
                "--benchmark",
                "VI_GSM8K",
                "--cross-trigger-preset",
                "vi",
                "--cross-trigger-keywords",
                "khoan đã, thử lại",
            ]
        )
        config, _ = build_pipeline_and_execution_options(args)
        self.assertEqual(config.cross_thinking.trigger_preset, CrossTriggerPreset.VI)
        keywords = config.cross_thinking.effective_trigger_keywords()
        self.assertIn("tuy nhiên", keywords)
        self.assertIn("khoan đã", keywords)
        self.assertIn("thử lại", keywords)
        self.assertNotIn("however", keywords)


if __name__ == "__main__":
    unittest.main()
