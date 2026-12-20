import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from src.data_payload.torch_data_payload import TorchDataPayload
from src.domain.data_structures.generation_input import GenerationInput
from src.domain.data_structures.step_action import StepAction
from src.domain.data_structures.step_state import StepState
from src.domain.data_structures.thinking_mode import ThinkingMode
from src.domain.logic.inference_engine import InferenceEngine
from src.outbound_adapters.data_ops.torch_data_ops import TorchDataOps
from src.outbound_adapters.latent_steppers.base.dirichlet_soft_thinking_stepper import (
    DirichletSoftThinkingStepper,
)
from src.outbound_adapters.latent_steppers.base.gumbel_soft_thinking_stepper import (
    GumbelSoftThinkingStepper,
)
from src.outbound_adapters.latent_steppers.base.soft_thinking_stepper import (
    SoftThinkingStepper,
)
from src.outbound_adapters.latent_steppers.wrappers.contrastive_regularized_stepper import (
    ContrastiveRegularizedStepper,
)
from src.outbound_adapters.switching_policies.pure_explicit_policy import (
    PureExplicitPolicy,
)
from src.outbound_adapters.switching_policies.pure_latent_policy import PureLatentPolicy
from src.outbound_adapters.switching_policies.selar_policy import SeLaRPolicy
from src.outbound_adapters.switching_policies.soft_thinking_policy import (
    SoftThinkingPolicy,
)
from src.outbound_adapters.switching_policies.swireasoning_policy import (
    SwiReasoningPolicy,
)
from src.outbound_adapters.switching_policies.zero_shot_policy import ZeroShotPolicy
from src.pipeline.config.modules.enums import ImplementationProfile, PolicyName
from src.pipeline.config.modules.forced_answer_config import ForcedAnswerConfig
from src.pipeline.config.modules.stepper_config import StepperConfig
from src.pipeline.config.modules.swireasoning_policy_config import (
    SwiReasoningPolicyConfig,
)
from src.pipeline.factories.policy_factory import build_switching_policy


def payload(values: list[float]) -> TorchDataPayload:
    return TorchDataPayload(torch.tensor(values, dtype=torch.float64))


def state_for(
    logits: list[float],
    *,
    step: int = 1,
    mode: ThinkingMode | None = ThinkingMode.LATENT,
    entropy: float = 1.0,
    dwell: int = 1,
    last_token_id: int | None = None,
) -> StepState:
    logits_payload = payload(logits)
    return StepState(
        step=step,
        max_steps=100,
        logits=logits_payload,
        entropy=entropy,
        most_probable_token_id=int(torch.argmax(logits_payload.as_tensor()).item()),
        current_mode=mode,
        is_mode_switched=False,
        dwell_steps=dwell,
        last_token_id=last_token_id,
    )


class TinyEmbeddingModel:
    def __init__(self, vocab_size: int = 8, hidden_size: int = 3) -> None:
        self.embeddings = torch.arange(
            vocab_size * hidden_size,
            dtype=torch.float64,
        ).reshape(vocab_size, hidden_size)
        self.last_embedded_ids: torch.Tensor | None = None

    def embed_tokens(self, token_ids: TorchDataPayload) -> TorchDataPayload:
        ids = token_ids.as_tensor()
        self.last_embedded_ids = ids
        return TorchDataPayload(self.embeddings[ids])


class OfficialDistributionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ops = TorchDataOps(device="cpu", prob_dtype=torch.float64)

    def test_sampling_topk_is_not_concept_max_topk(self) -> None:
        logits = payload([4.0, 3.0, 2.0, 1.0])
        weights, token_ids = self.ops.extract_concept_candidates(
            logits=logits,
            temperature=1.0,
            max_candidate_tokens=2,
            cumulative_prob_threshold=0.7,
            sampling_top_k=3,
            min_p=0.0,
        )

        full_probs = torch.softmax(logits.as_tensor(), dim=-1)
        sampling_probs = full_probs[:3] / full_probs[:3].sum()
        expected = sampling_probs[:2] / sampling_probs[:2].sum()
        torch.testing.assert_close(weights.as_tensor(), expected)
        self.assertEqual(token_ids.as_tensor().tolist(), [0, 1])

        # Using max_candidate_tokens as the initial sampling top-k gives a
        # different top-p cutoff for this threshold.
        legacy_weights, legacy_ids = self.ops.extract_concept_candidates(
            logits=logits,
            temperature=1.0,
            max_candidate_tokens=2,
            cumulative_prob_threshold=0.7,
        )
        self.assertEqual(legacy_ids.as_tensor().tolist(), [0])
        self.assertFalse(
            torch.allclose(weights.as_tensor(), legacy_weights.as_tensor())
        )

    def test_dirichlet_precedes_concept_selection_and_preserves_filter_zeros(self) -> None:
        logits = payload([4.0, 3.0, 2.0, 1.0])
        noisy_full_distribution = payload([0.05, 0.05, 0.90, 0.0])
        with patch.object(
            self.ops,
            "sample_dirichlet_weights",
            return_value=noisy_full_distribution,
        ) as dirichlet:
            weights, token_ids = self.ops.extract_concept_candidates(
                logits=logits,
                temperature=1.0,
                max_candidate_tokens=2,
                cumulative_prob_threshold=1.0,
                sampling_top_k=3,
                min_p=0.0,
                dirichlet_concentration_scale=4.0,
            )

        full_input = dirichlet.call_args.kwargs["weights"].as_tensor()
        self.assertEqual(full_input.shape, (4,))
        self.assertEqual(float(full_input[3]), 0.0)
        self.assertEqual(token_ids.as_tensor().tolist(), [2, 0])
        torch.testing.assert_close(
            weights.as_tensor(),
            torch.tensor([0.90 / 0.95, 0.05 / 0.95], dtype=torch.float64),
        )

        # Neu concept top-2 chay truoc Dirichlet, token 2 khong the quay lai.
        self.assertIn(2, token_ids.as_tensor().tolist())

    def test_gumbel_changes_representative_and_sorts_ids_with_weights(self) -> None:
        model = TinyEmbeddingModel(vocab_size=4)
        stepper = GumbelSoftThinkingStepper(
            model=model,
            data_ops=self.ops,
            temperature=1.0,
            max_candidate_tokens=2,
            cumulative_prob_threshold=1.0,
            gumbel_temperature=0.5,
            sampling_top_k=3,
            min_p=0.0,
            official_source=True,
        )
        state = state_for([4.0, 3.0, 2.0, 1.0])
        with patch.object(
            self.ops,
            "sample_gumbel_softmax_weights",
            return_value=payload([0.1, 0.9]),
        ) as gumbel:
            stepper.compute_next_embed(state)

        self.assertEqual(gumbel.call_args.kwargs["weights"].as_tensor().shape, (2,))
        self.assertEqual(stepper.last_representative_token_id, 1)
        self.assertEqual(state.latent_representative_token_id, 1)
        self.assertNotEqual(stepper.last_representative_token_id, 0)
        self.assertEqual(model.last_embedded_ids.tolist(), [1, 0])

    def test_dirichlet_applies_in_official_source_raw_full_vocab_mode(self) -> None:
        stepper = DirichletSoftThinkingStepper(
            model=TinyEmbeddingModel(vocab_size=4),
            data_ops=self.ops,
            temperature=1.0,
            max_candidate_tokens=2,
            cumulative_prob_threshold=1.0,
            concentration_scale=4.0,
            official_source=True,
            raw_full_vocab=True,
        )
        with patch.object(
            self.ops,
            "sample_dirichlet_weights",
            return_value=payload([0.7, 0.1, 0.1, 0.1]),
        ) as dirichlet:
            stepper.compute_next_embed(state_for([4.0, 3.0, 2.0, 1.0]))
        self.assertEqual(dirichlet.call_count, 1)
        self.assertEqual(dirichlet.call_args.kwargs["weights"].as_tensor().shape, (4,))

    def test_vanilla_transform_is_identity_and_keeps_raw_argmax(self) -> None:
        stepper = SoftThinkingStepper(
            model=TinyEmbeddingModel(vocab_size=4),
            data_ops=self.ops,
            temperature=1.0,
            max_candidate_tokens=2,
            cumulative_prob_threshold=1.0,
            sampling_top_k=3,
            min_p=0.0,
            official_source=True,
        )
        state = state_for([4.0, 3.0, 2.0, 1.0])
        original = state.logits.as_tensor().clone()
        stepper.compute_next_embed(state)
        self.assertEqual(stepper.last_representative_token_id, 0)
        torch.testing.assert_close(state.logits.as_tensor(), original)

    def test_sampling_min_p_filters_low_probability_tail(self) -> None:
        logits = torch.tensor([4.0, 3.0, 2.0, 1.0], dtype=torch.float64)
        probs, token_ids = self.ops._select_truncated_distribution(
            logits_1d=logits,
            temperature=1.0,
            max_candidate_tokens=4,
            cumulative_prob_threshold=1.0,
            min_p=0.25,
        )
        full_probs = torch.softmax(logits, dim=-1)
        self.assertEqual(token_ids.tolist(), [0, 1])
        torch.testing.assert_close(probs, full_probs[:2] / full_probs[:2].sum())

    def test_swi_raw_mode_embeds_the_entire_vocabulary(self) -> None:
        model = TinyEmbeddingModel(vocab_size=4)
        stepper = SoftThinkingStepper(
            model=model,
            data_ops=self.ops,
            temperature=1.0,
            max_candidate_tokens=2,
            cumulative_prob_threshold=1.0,
            raw_full_vocab=True,
        )
        stepper.compute_next_embed(state_for([4.0, 3.0, 2.0, 1.0]))
        self.assertEqual(model.last_embedded_ids.tolist(), [0, 1, 2, 3])


class SeLaRTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ops = TorchDataOps(device="cpu", prob_dtype=torch.float64)

    def test_official_entropy_uses_filtered_generation_distribution(self) -> None:
        logits = payload([2.0, 1.0, 0.0, -1.0])
        actual = self.ops.compute_normalized_candidate_entropy(
            logits=logits,
            max_candidate_tokens=3,
            temperature=0.6,
            sampling_top_k=2,
            cumulative_prob_threshold=1.0,
            min_p=0.0,
            min_p_is_relative=False,
        )

        generation_probs = torch.softmax(logits.as_tensor() / 0.6, dim=-1)
        generation_probs = generation_probs[:2] / generation_probs[:2].sum()
        entropy = -(generation_probs * generation_probs.log()).sum()
        expected = float((entropy / math.log(3.0)).item())
        self.assertAlmostEqual(actual, expected, places=12)

        raw_paper_entropy = self.ops.compute_normalized_candidate_entropy(
            logits=logits,
            max_candidate_tokens=3,
            temperature=1.0,
        )
        self.assertNotAlmostEqual(actual, raw_paper_entropy, places=6)

    def test_contrastive_wrapper_reuses_policy_gate_entropy(self) -> None:
        class RecordingOps(TorchDataOps):
            def __init__(self) -> None:
                super().__init__(device="cpu", prob_dtype=torch.float64)
                self.entropy_calls = 0
                self.regularization_entropy: float | None = None

            def compute_normalized_candidate_entropy(self, **kwargs) -> float:
                self.entropy_calls += 1
                return 0.75

            def apply_contrastive_regularization(
                self, soft_embedding, dominant_embedding, normalized_entropy
            ):
                self.regularization_entropy = normalized_entropy
                return soft_embedding

        class BaseStepper:
            def reset(self) -> None:
                pass

            def compute_next_embed(self, state):
                return TorchDataPayload(torch.zeros(1, 1, 3, dtype=torch.float64))

        ops = RecordingOps()
        policy = SeLaRPolicy(
            data_ops=ops,
            max_candidate_tokens=3,
            temperature=1.0,
            entropy_threshold=0.5,
            inject_token_ids=[],
            forced_answer_token_limit=128,
            think_end_token_id=None,
        )
        state = state_for([2.0, 1.0, 0.0, -1.0])
        policy.decide(state)
        self.assertEqual(state.normalized_entropy, 0.75)

        wrapper = ContrastiveRegularizedStepper(
            base_stepper=BaseStepper(),
            model=TinyEmbeddingModel(vocab_size=4),
            data_ops=ops,
            max_candidate_tokens=3,
            temperature=1.0,
        )
        wrapper.compute_next_embed(state)
        self.assertEqual(ops.entropy_calls, 1)
        self.assertEqual(ops.regularization_entropy, 0.75)

    def test_contrastive_equations_include_epsilon(self) -> None:
        tiny_difference = torch.finfo(torch.float64).eps / 10.0
        soft = TorchDataPayload(
            torch.tensor([[[tiny_difference, 0.0]]], dtype=torch.float64)
        )
        dominant = TorchDataPayload(torch.zeros(1, 1, 2, dtype=torch.float64))
        actual = self.ops.apply_contrastive_regularization(
            soft_embedding=soft,
            dominant_embedding=dominant,
            normalized_entropy=0.5,
        ).as_tensor()
        norm = tiny_difference
        eps = torch.finfo(torch.float64).eps
        expected_x = tiny_difference + 0.5 * (
            tiny_difference / (norm + eps)
        ) * norm
        self.assertAlmostEqual(float(actual[0, 0, 0]), expected_x, places=15)
        self.assertGreater(float(actual[0, 0, 0]), tiny_difference)
        self.assertLess(float(actual[0, 0, 0]), tiny_difference * 1.1)


class SwiProfileTests(unittest.TestCase):
    @staticmethod
    def make_policy(official: bool, max_switch_count: int) -> SwiReasoningPolicy:
        return SwiReasoningPolicy(
            explicit_to_latent_window=0,
            max_switch_count=max_switch_count,
            convergence_inject_token_ids=[8],
            termination_inject_token_ids=[9, 10],
            termination_token_limit=32,
            forced_answer_inject_token_ids=[],
            forced_answer_token_limit=128,
            think_end_token_id=None,
            official_source=official,
        )

    def drive_to_switch(self, policy: SwiReasoningPolicy, count: int):
        decision = policy.decide(state_for([1.0, 0.0], mode=None, entropy=10.0))
        self.assertEqual(decision.mode, ThinkingMode.LATENT)
        for switch_count in range(1, count + 1):
            decision = policy.decide(
                state_for(
                    [1.0, 0.0],
                    step=switch_count + 1,
                    mode=ThinkingMode.LATENT,
                    entropy=10.0 - switch_count,
                )
            )
        return decision

    def test_paper_thresholds_queue_for_next_step(self) -> None:
        policy = self.make_policy(official=False, max_switch_count=4)
        first_half = self.drive_to_switch(policy, 2)
        self.assertEqual(first_half.action, StepAction.RUN_LATENT_STEPPER)
        self.assertEqual(first_half.queue_token_ids, [8])
        self.assertEqual(first_half.inject_token_ids, [])

        term_policy = self.make_policy(official=False, max_switch_count=4)
        termination = self.drive_to_switch(term_policy, 5)
        self.assertEqual(termination.action, StepAction.RUN_LATENT_STEPPER)
        self.assertEqual(termination.queue_token_ids, [9, 10])
        self.assertEqual(term_policy.termination_end_step, 6 + 2 + 32)

    def test_official_thresholds_and_readable_latent_action(self) -> None:
        policy = self.make_policy(official=True, max_switch_count=2)
        first_switch = self.drive_to_switch(policy, 1)
        self.assertEqual(first_switch.queue_token_ids, [])
        self.assertEqual(first_switch.action, StepAction.SAMPLE_AND_RUN_LATENT)

        official_convergence = self.drive_to_switch(policy, 2)
        self.assertEqual(official_convergence.queue_token_ids, [8])
        still_convergence = self.drive_to_switch(
            self.make_policy(official=True, max_switch_count=2), 4
        )
        self.assertEqual(still_convergence.queue_token_ids, [8])
        termination = self.drive_to_switch(
            self.make_policy(official=True, max_switch_count=2), 5
        )
        self.assertEqual(termination.queue_token_ids, [9, 10])
        self.assertEqual(termination.action, StepAction.SAMPLE_AND_RUN_LATENT)


class EngineStopReasonTests(unittest.TestCase):
    class Model:
        def __init__(self, stop_token_ids: set[int]) -> None:
            self.stop_token_ids = stop_token_ids
            self.forward_embed_calls = 0

        def encode(self, text):
            return TorchDataPayload(torch.tensor([[0]], dtype=torch.long))

        def decode(self, token_ids):
            return " ".join(str(token_id) for token_id in token_ids)

        def embed_tokens(self, token_ids):
            ids = token_ids.as_tensor()
            return TorchDataPayload(
                torch.ones(*ids.shape, 2, dtype=torch.float64)
            )

        def forward_tokens(self, token_ids, past_context=None):
            return payload([0.0, 1.0, -1.0]), TorchDataPayload(torch.tensor([0]))

        def forward_embeds(self, token_embeds, past_context=None):
            self.forward_embed_calls += 1
            return payload([0.0, 1.0, -1.0]), TorchDataPayload(torch.tensor([0]))

        def is_stop_token(self, token_id):
            return token_id in self.stop_token_ids

    @staticmethod
    def generation_input(max_steps: int) -> GenerationInput:
        return GenerationInput(
            prompt="q",
            max_steps=max_steps,
            temperature=0.0,
            max_candidate_tokens=1,
            cumulative_prob_threshold=1.0,
        )

    def engine(self, policy, model, latent_stepper=None) -> InferenceEngine:
        return InferenceEngine(
            model=model,
            data_ops=TorchDataOps(device="cpu", prob_dtype=torch.float64),
            policy=policy,
            latent_stepper=latent_stepper,
            think_end_text="</think>",
        )

    def test_zero_shot_token_limit(self) -> None:
        output = self.engine(
            ZeroShotPolicy(inject_token_ids=[7, 8], forced_answer_token_limit=1),
            self.Model(stop_token_ids={99}),
        ).generate(self.generation_input(max_steps=3))
        self.assertEqual(output.stop_reason, "ZERO_SHOT_TOKEN_LIMIT")
        self.assertEqual(output.text, "7 8 1")

    def test_explicit_eos_and_max_steps(self) -> None:
        eos_policy = PureExplicitPolicy([], 128, think_end_token_id=None)
        eos = self.engine(eos_policy, self.Model(stop_token_ids={1})).generate(
            self.generation_input(max_steps=3)
        )
        self.assertEqual(eos.stop_reason, "EOS")

        max_policy = PureExplicitPolicy([], 128, think_end_token_id=None)
        maxed = self.engine(max_policy, self.Model(stop_token_ids={99})).generate(
            self.generation_input(max_steps=2)
        )
        self.assertEqual(maxed.stop_reason, "MAX_STEPS")

    def test_forced_answer_has_independent_answer_token_limit(self) -> None:
        policy = PureExplicitPolicy([7], 1, think_end_token_id=None)
        output = self.engine(policy, self.Model(stop_token_ids={99})).generate(
            self.generation_input(max_steps=5)
        )
        self.assertEqual(output.stop_reason, "ANSWER_TOKEN_LIMIT")
        self.assertEqual(output.text, "1 1 1 7 1")

    def test_latent_representative_eos_stops_before_embed_forward(self) -> None:
        class EosStepper:
            def __init__(self) -> None:
                self.last_representative_token_id = None

            def reset(self) -> None:
                self.last_representative_token_id = None

            def compute_next_embed(self, state):
                self.last_representative_token_id = 99
                state.latent_representative_token_id = 99
                return TorchDataPayload(torch.zeros(1, 1, 2, dtype=torch.float64))

        model = self.Model(stop_token_ids={99})
        policy = PureLatentPolicy([], [], 128, think_end_token_id=None)
        output = self.engine(policy, model, EosStepper()).generate(
            self.generation_input(max_steps=3)
        )
        self.assertEqual(output.stop_reason, "EOS")
        self.assertEqual(output.latent_token_ids, [99])
        self.assertEqual(model.forward_embed_calls, 0)

    def test_stochastic_think_end_is_checked_after_noise_before_soft_forward(self) -> None:
        class ThinkEndStepper:
            def __init__(self) -> None:
                self.last_representative_token_id = None

            def reset(self) -> None:
                self.last_representative_token_id = None

            def compute_next_embed(self, state):
                self.last_representative_token_id = 9
                state.latent_representative_token_id = 9
                return TorchDataPayload(torch.zeros(1, 1, 2, dtype=torch.float64))

        ops = TorchDataOps(device="cpu", prob_dtype=torch.float64)
        policy = SoftThinkingPolicy(
            think_end_inject_token_ids=[9],
            forced_answer_inject_token_ids=[],
            forced_answer_token_limit=128,
            entropy_threshold=0.001,
            min_confident_steps=128,
            think_end_token_id=9,
            data_ops=ops,
            temperature=0.6,
            stochastic_transform=True,
        )
        model = self.Model(stop_token_ids={99})
        output = self.engine(policy, model, ThinkEndStepper()).generate(
            self.generation_input(max_steps=2)
        )
        self.assertEqual(model.forward_embed_calls, 0)
        self.assertEqual(output.text, "9")
        self.assertEqual(output.stop_reason, "MAX_STEPS")

    def test_cold_stop_then_max_budget_reports_max_steps(self) -> None:
        ops = TorchDataOps(device="cpu", prob_dtype=torch.float64)
        policy = SoftThinkingPolicy(
            think_end_inject_token_ids=[9],
            forced_answer_inject_token_ids=[],
            forced_answer_token_limit=128,
            entropy_threshold=100.0,
            min_confident_steps=1,
            think_end_token_id=9,
            data_ops=ops,
            temperature=0.6,
        )
        output = self.engine(policy, self.Model(stop_token_ids={99})).generate(
            self.generation_input(max_steps=1)
        )
        self.assertEqual(output.text, "9")
        self.assertEqual(output.stop_reason, "MAX_STEPS")


class ConfigurationAndBaselineTests(unittest.TestCase):
    def test_new_defaults_and_zero_shot_direct_prefix_are_opt_in_independent(self) -> None:
        self.assertFalse(ForcedAnswerConfig().enabled)
        self.assertEqual(SwiReasoningPolicyConfig().termination_token_limit, 32)

        class TokenModel:
            def encode_plain_tokens(self, text):
                if text == "DIRECT":
                    return [7, 8]
                return [9]

        config = SimpleNamespace(
            policy_name=PolicyName.ZERO_SHOT,
            implementation_profile=ImplementationProfile.PAPER,
            forced_answer=ForcedAnswerConfig(
                enabled=False,
                inject_text="DIRECT",
                token_limit=2,
            ),
            generation=SimpleNamespace(max_steps=4),
        )
        policy = build_switching_policy(
            model=TokenModel(),
            data_ops=TorchDataOps(device="cpu", prob_dtype=torch.float64),
            config=config,
        )
        self.assertIsInstance(policy, ZeroShotPolicy)
        self.assertEqual(policy.inject_token_ids, [7, 8])

    def test_forced_answer_disabled_does_not_inject_baseline(self) -> None:
        policy = PureExplicitPolicy([], 128, think_end_token_id=None)
        decision = policy.decide(
            state_for([1.0, 0.0], step=100, mode=ThinkingMode.EXPLICIT)
        )
        self.assertEqual(decision.action, StepAction.SAMPLE_TOKEN)
        self.assertEqual(decision.inject_token_ids, [])


if __name__ == "__main__":
    unittest.main()
