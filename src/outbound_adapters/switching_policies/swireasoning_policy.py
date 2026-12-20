from collections.abc import Iterable

from src.domain.data_structures.policy_decision import PolicyDecision
from src.domain.data_structures.step_action import StepAction
from src.domain.data_structures.step_state import StepState
from src.domain.data_structures.thinking_mode import ThinkingMode
from src.domain.ports.outbound.switching_policy import SwitchingPolicyOutboundPort


class SwiReasoningPolicy(SwitchingPolicyOutboundPort):
    def __init__(
        self,
        explicit_to_latent_window: int,
        max_switch_count: int | None,
        convergence_inject_token_ids: list[int],
        termination_inject_token_ids: list[int],
        forced_answer_token_limit: int,
        think_end_token_id: int | None,
        termination_token_limit: int = 32,
        forced_answer_inject_token_ids: list[int] | None = None,
        official_source: bool = False,
        math_token_ids: Iterable[int] | None = None,
    ) -> None:
        if explicit_to_latent_window < 0:
            raise ValueError("explicit_to_latent_window must be non-negative.")
        if max_switch_count is not None and max_switch_count < 1:
            raise ValueError("max_switch_count must be None or at least 1.")
        if forced_answer_token_limit < 1:
            raise ValueError("forced_answer_token_limit must be at least 1.")
        if termination_token_limit < 1:
            raise ValueError("termination_token_limit must be at least 1.")

        self.explicit_to_latent_window = explicit_to_latent_window
        self.max_switch_count = max_switch_count
        self.convergence_inject_token_ids = list(convergence_inject_token_ids)
        self.termination_inject_token_ids = list(termination_inject_token_ids)
        self.termination_token_limit = termination_token_limit
        self.forced_answer_inject_token_ids = list(
            forced_answer_inject_token_ids or []
        )
        self.forced_answer_token_limit = forced_answer_token_limit
        self.think_end_token_id = think_end_token_id
        self.official_source = official_source
        self.math_token_ids = frozenset(math_token_ids or [])

        self.reserved_steps = (
            len(self.forced_answer_inject_token_ids) + forced_answer_token_limit
            if self.forced_answer_inject_token_ids
            else 0
        )

        self.reference_entropy: float | None = None
        self.switch_count: int = 0
        self.termination_end_step: int | None = None
        self.has_forced_budget_exit: bool = False
        self.has_naturally_exited_thinking: bool = False
        self.skip_next_think_end_check: bool = False

    def reset(self) -> None:
        self.reference_entropy = None
        self.switch_count = 0
        self.termination_end_step = None
        self.has_forced_budget_exit = False
        self.has_naturally_exited_thinking = False
        self.skip_next_think_end_check = False

    def should_force_discrete(self, token_id: int, state: StepState) -> bool:
        return self.official_source and token_id in self.math_token_ids

    def decide(self, state: StepState) -> PolicyDecision:
        if self.reserved_steps >= state.max_steps:
            raise ValueError("Forced-answer budget must be smaller than max_steps.")

        if self.termination_end_step is not None:
            return self._decide_during_termination_countdown(state)

        if self.skip_next_think_end_check:
            self.skip_next_think_end_check = False
        elif (
            state.dwell_steps > 0
            and self.think_end_token_id is not None
            and state.last_token_id == self.think_end_token_id
        ):
            self.has_naturally_exited_thinking = True

        if self.has_naturally_exited_thinking:
            return PolicyDecision(
                mode=ThinkingMode.EXPLICIT,
                action=StepAction.SAMPLE_TOKEN,
                inject_token_ids=[],
                metadata={"transition_reason": "THINK_END"},
            )

        if (
            self.forced_answer_inject_token_ids
            and not self.has_forced_budget_exit
            and state.step > state.max_steps - self.reserved_steps
        ):
            self.has_forced_budget_exit = True
            return PolicyDecision(
                mode=ThinkingMode.EXPLICIT,
                action=StepAction.INJECT_TOKENS,
                inject_token_ids=list(self.forced_answer_inject_token_ids),
                metadata={
                    "transition_reason": "BUDGET_FORCED_ANSWER",
                    "answer_token_limit": self.forced_answer_token_limit,
                },
            )

        if self.has_forced_budget_exit:
            return PolicyDecision(
                mode=ThinkingMode.EXPLICIT,
                action=StepAction.SAMPLE_TOKEN,
                inject_token_ids=[],
            )

        if state.step == 1 or state.current_mode is None:
            self.reference_entropy = state.entropy
            return self._latent_decision(ThinkingMode.LATENT)

        if self.reference_entropy is None:
            raise ValueError("Swi reference entropy was not initialized.")

        if state.current_mode == ThinkingMode.LATENT:
            return self._decide_from_latent(state)

        return self._decide_from_explicit(state)

    def _decide_during_termination_countdown(self, state: StepState) -> PolicyDecision:
        if self.termination_end_step is None:
            raise ValueError("Swi termination countdown was not initialized.")
        if state.step > self.termination_end_step:
            return PolicyDecision(
                mode=ThinkingMode.EXPLICIT,
                action=StepAction.STOP,
                inject_token_ids=[],
                stop_reason="SWI_SWITCH_TERMINATION",
            )
        return PolicyDecision(
            mode=ThinkingMode.EXPLICIT,
            action=StepAction.SAMPLE_TOKEN,
            inject_token_ids=[],
        )

    def _decide_from_latent(self, state: StepState) -> PolicyDecision:
        if self.reference_entropy is None:
            raise ValueError("Swi reference entropy was not initialized.")
        if state.entropy < self.reference_entropy:
            self.reference_entropy = state.entropy
            self.switch_count += 1
            return self._decide_on_switch_to_explicit(state)

        return self._latent_decision(ThinkingMode.LATENT)

    def _decide_from_explicit(self, state: StepState) -> PolicyDecision:
        if self.reference_entropy is None:
            raise ValueError("Swi reference entropy was not initialized.")
        if (
            state.entropy > self.reference_entropy
            and state.dwell_steps >= self.explicit_to_latent_window
        ):
            self.reference_entropy = state.entropy
            return self._latent_decision(ThinkingMode.LATENT)

        return PolicyDecision(
            mode=ThinkingMode.EXPLICIT,
            action=StepAction.SAMPLE_TOKEN,
            inject_token_ids=[],
        )

    def _decide_on_switch_to_explicit(self, state: StepState) -> PolicyDecision:
        if self.max_switch_count is not None:
            if self.official_source:
                convergence_triggered = (
                    self.max_switch_count
                    <= self.switch_count
                    <= 2 * self.max_switch_count
                )
                termination_triggered = self.switch_count > 2 * self.max_switch_count
            else:
                convergence_triggered = (
                    self.max_switch_count / 2.0
                    <= self.switch_count
                    <= self.max_switch_count
                )
                termination_triggered = self.switch_count > self.max_switch_count

            if termination_triggered:
                inject_len = len(self.termination_inject_token_ids)
                self.termination_end_step = (
                    state.step + inject_len + self.termination_token_limit
                )
                return PolicyDecision(
                    mode=ThinkingMode.EXPLICIT,
                    action=self._latent_action(),
                    inject_token_ids=[],
                    queue_token_ids=list(self.termination_inject_token_ids),
                    metadata={"transition_reason": "SWI_SWITCH_TERMINATION"},
                )

            if convergence_triggered:
                self.skip_next_think_end_check = True
                return PolicyDecision(
                    mode=ThinkingMode.EXPLICIT,
                    action=self._latent_action(),
                    inject_token_ids=[],
                    queue_token_ids=list(self.convergence_inject_token_ids),
                )

        return self._latent_decision(ThinkingMode.EXPLICIT)

    def _latent_decision(self, mode: ThinkingMode) -> PolicyDecision:
        return PolicyDecision(
            mode=mode,
            action=self._latent_action(),
            inject_token_ids=[],
        )

    def _latent_action(self) -> StepAction:
        if self.official_source:
            # Official SwiR records a readable sampled token at every step,
            # including steps whose next model input is a soft embedding.
            return StepAction.SAMPLE_AND_RUN_LATENT
        return StepAction.RUN_LATENT_STEPPER
