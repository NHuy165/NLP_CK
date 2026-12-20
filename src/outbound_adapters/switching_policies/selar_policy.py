from collections.abc import Iterable

from src.domain.data_structures.policy_decision import PolicyDecision
from src.domain.data_structures.step_action import StepAction
from src.domain.data_structures.step_state import StepState
from src.domain.data_structures.thinking_mode import ThinkingMode
from src.domain.ports.outbound.data_ops import DataOpsOutboundPort
from src.domain.ports.outbound.switching_policy import SwitchingPolicyOutboundPort


class SeLaRPolicy(SwitchingPolicyOutboundPort):
    def __init__(
        self,
        data_ops: DataOpsOutboundPort,
        max_candidate_tokens: int,
        temperature: float,
        entropy_threshold: float,
        inject_token_ids: list[int],
        forced_answer_token_limit: int,
        think_end_token_id: int | None,
        official_source: bool = False,
        generation_top_k: int = 20,
        generation_top_p: float = 0.95,
        generation_min_p: float = 0.0,
        math_token_ids: Iterable[int] | None = None,
        think_end_control: bool = False,
    ) -> None:
        if max_candidate_tokens < 2:
            raise ValueError("SeLaR requires at least two candidates.")
        if temperature <= 0.0:
            raise ValueError("temperature must be positive.")
        if not 0.0 <= entropy_threshold <= 1.0:
            raise ValueError("entropy_threshold must be in [0, 1].")
        if forced_answer_token_limit < 1:
            raise ValueError("forced_answer_token_limit must be at least 1.")
        if generation_top_k < 1:
            raise ValueError("generation_top_k must be at least 1.")
        if not 0.0 < generation_top_p <= 1.0:
            raise ValueError("generation_top_p must be in (0, 1].")
        if not 0.0 <= generation_min_p <= 1.0:
            raise ValueError("generation_min_p must be in [0, 1].")

        self.data_ops = data_ops
        self.max_candidate_tokens = max_candidate_tokens
        self.temperature = temperature
        self.entropy_threshold = entropy_threshold
        self.inject_token_ids = list(inject_token_ids)
        self.forced_answer_token_limit = forced_answer_token_limit
        self.reserved_steps = (
            len(self.inject_token_ids) + forced_answer_token_limit
            if self.inject_token_ids
            else 0
        )
        self.think_end_token_id = think_end_token_id
        self.official_source = official_source
        self.generation_top_k = generation_top_k
        self.generation_top_p = generation_top_p
        self.generation_min_p = generation_min_p
        self.math_token_ids = frozenset(math_token_ids or [])
        self.think_end_control = think_end_control
        self.has_forced_budget_exit = False
        self.has_exited_thinking = False

    def reset(self) -> None:
        self.has_forced_budget_exit = False
        self.has_exited_thinking = False

    def should_force_discrete(self, token_id: int, state: StepState) -> bool:
        """Official SeLaR keeps sampled mathematical symbols discrete."""
        return self.official_source and token_id in self.math_token_ids

    def decide(self, state: StepState) -> PolicyDecision:
        if self.reserved_steps >= state.max_steps:
            raise ValueError("Forced-answer budget must be smaller than max_steps.")

        if (
            self.think_end_control
            and self.think_end_token_id is not None
            and state.last_token_id == self.think_end_token_id
        ):
            self.has_exited_thinking = True

        if (
            self.inject_token_ids
            and not self.has_forced_budget_exit
            and not self.has_exited_thinking
            and state.step > state.max_steps - self.reserved_steps
        ):
            self.has_forced_budget_exit = True
            self.has_exited_thinking = True
            return PolicyDecision(
                mode=ThinkingMode.EXPLICIT,
                action=StepAction.INJECT_TOKENS,
                inject_token_ids=list(self.inject_token_ids),
                metadata={
                    "transition_reason": "BUDGET_FORCED_ANSWER",
                    "answer_token_limit": self.forced_answer_token_limit,
                },
            )

        if self.has_forced_budget_exit or self.has_exited_thinking:
            return PolicyDecision(
                mode=ThinkingMode.EXPLICIT,
                action=StepAction.SAMPLE_TOKEN,
                inject_token_ids=[],
            )

        if (
            self.think_end_control
            and self.think_end_token_id is not None
            and state.most_probable_token_id == self.think_end_token_id
        ):
            return PolicyDecision(
                mode=ThinkingMode.EXPLICIT,
                action=StepAction.SAMPLE_TOKEN,
                inject_token_ids=[],
                metadata={"transition_reason": "THINK_END"},
            )

        entropy_kwargs: dict[str, object] = {}
        if self.official_source:
            entropy_kwargs = {
                "sampling_top_k": self.generation_top_k,
                "cumulative_prob_threshold": self.generation_top_p,
                "min_p": self.generation_min_p,
                # SeLaReasoning's apply_sampling_filter uses absolute min-p.
                "min_p_is_relative": False,
            }
        normalized_entropy = self.data_ops.compute_normalized_candidate_entropy(
            logits=state.logits,
            max_candidate_tokens=self.max_candidate_tokens,
            temperature=self.temperature,
            **entropy_kwargs,  # type: ignore[arg-type]
        )
        state.normalized_entropy = normalized_entropy

        is_deterministic = (
            normalized_entropy < self.entropy_threshold
            if self.official_source
            else normalized_entropy <= self.entropy_threshold
        )
        if is_deterministic:
            return PolicyDecision(
                mode=ThinkingMode.EXPLICIT,
                action=StepAction.SAMPLE_TOKEN,
                inject_token_ids=[],
            )

        return PolicyDecision(
            mode=ThinkingMode.LATENT,
            action=StepAction.SAMPLE_AND_RUN_LATENT,
            inject_token_ids=[],
        )
