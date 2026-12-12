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
    ) -> None:
        assert explicit_to_latent_window >= 0
        assert max_switch_count is None or max_switch_count >= 1
        assert forced_answer_token_limit >= 1

        self.explicit_to_latent_window = explicit_to_latent_window
        self.max_switch_count = max_switch_count
        self.convergence_inject_token_ids = list(convergence_inject_token_ids)
        self.termination_inject_token_ids = list(termination_inject_token_ids)
        self.forced_answer_token_limit = forced_answer_token_limit
        self.think_end_token_id = think_end_token_id

        self.reserved_steps = (
            len(self.termination_inject_token_ids) + forced_answer_token_limit
            if self.termination_inject_token_ids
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

    def decide(self, state: StepState) -> PolicyDecision:
        assert self.reserved_steps < state.max_steps

        if self.termination_end_step is not None:
            return self._decide_during_termination_countdown(state)

        if self.skip_next_think_end_check:
            self.skip_next_think_end_check = False
        elif (
            state.current_mode == ThinkingMode.EXPLICIT
            and state.dwell_steps > 0
            and self.think_end_token_id is not None
            and state.last_token_id == self.think_end_token_id
        ):
            self.has_naturally_exited_thinking = True

        if self.has_naturally_exited_thinking:
            return PolicyDecision(
                mode=ThinkingMode.EXPLICIT,
                action=StepAction.SAMPLE_TOKEN,
                inject_token_ids=[],
            )

        if (
            self.termination_inject_token_ids
            and not self.has_forced_budget_exit
            and state.step > state.max_steps - self.reserved_steps
        ):
            self.has_forced_budget_exit = True
            return PolicyDecision(
                mode=ThinkingMode.EXPLICIT,
                action=StepAction.INJECT_TOKENS,
                inject_token_ids=list(self.termination_inject_token_ids),
            )

        if self.has_forced_budget_exit:
            return PolicyDecision(
                mode=ThinkingMode.EXPLICIT,
                action=StepAction.SAMPLE_TOKEN,
                inject_token_ids=[],
            )

        if state.step == 1 or state.current_mode is None:
            self.reference_entropy = state.entropy
            return PolicyDecision(
                mode=ThinkingMode.LATENT,
                action=StepAction.RUN_LATENT_STEPPER,
                inject_token_ids=[],
            )

        assert self.reference_entropy is not None

        if state.current_mode == ThinkingMode.LATENT:
            return self._decide_from_latent(state)

        return self._decide_from_explicit(state)

    def _decide_during_termination_countdown(self, state: StepState) -> PolicyDecision:
        assert self.termination_end_step is not None
        if state.step > self.termination_end_step:
            return PolicyDecision(
                mode=ThinkingMode.EXPLICIT,
                action=StepAction.STOP,
                inject_token_ids=[],
            )
        return PolicyDecision(
            mode=ThinkingMode.EXPLICIT,
            action=StepAction.SAMPLE_TOKEN,
            inject_token_ids=[],
        )

    def _decide_from_latent(self, state: StepState) -> PolicyDecision:
        assert self.reference_entropy is not None
        if state.entropy < self.reference_entropy:
            self.reference_entropy = state.entropy
            self.switch_count += 1
            return self._decide_on_switch_to_explicit(state)

        return PolicyDecision(
            mode=ThinkingMode.LATENT,
            action=StepAction.RUN_LATENT_STEPPER,
            inject_token_ids=[],
        )

    def _decide_from_explicit(self, state: StepState) -> PolicyDecision:
        assert self.reference_entropy is not None
        if (
            state.entropy > self.reference_entropy
            and state.dwell_steps >= self.explicit_to_latent_window
        ):
            self.reference_entropy = state.entropy
            return PolicyDecision(
                mode=ThinkingMode.LATENT,
                action=StepAction.RUN_LATENT_STEPPER,
                inject_token_ids=[],
            )

        return PolicyDecision(
            mode=ThinkingMode.EXPLICIT,
            action=StepAction.SAMPLE_TOKEN,
            inject_token_ids=[],
        )

    def _decide_on_switch_to_explicit(self, state: StepState) -> PolicyDecision:
        if (
            self.max_switch_count is not None
            and self.switch_count > self.max_switch_count
        ):
            if self.termination_inject_token_ids:
                inject_len = len(self.termination_inject_token_ids)
                self.termination_end_step = (
                    state.step + inject_len - 1 + self.forced_answer_token_limit
                )
                return PolicyDecision(
                    mode=ThinkingMode.EXPLICIT,
                    action=StepAction.INJECT_TOKENS,
                    inject_token_ids=list(self.termination_inject_token_ids),
                )
            self.termination_end_step = state.step + self.forced_answer_token_limit - 1
            return PolicyDecision(
                mode=ThinkingMode.EXPLICIT,
                action=StepAction.SAMPLE_TOKEN,
                inject_token_ids=[],
            )

        if (
            self.max_switch_count is not None
            and self.max_switch_count / 2.0
            <= self.switch_count
            <= self.max_switch_count
            and self.convergence_inject_token_ids
        ):
            self.skip_next_think_end_check = True
            return PolicyDecision(
                mode=ThinkingMode.EXPLICIT,
                action=StepAction.INJECT_TOKENS,
                inject_token_ids=list(self.convergence_inject_token_ids),
            )

        return PolicyDecision(
            mode=ThinkingMode.EXPLICIT,
            action=StepAction.RUN_LATENT_STEPPER,
            inject_token_ids=[],
        )
