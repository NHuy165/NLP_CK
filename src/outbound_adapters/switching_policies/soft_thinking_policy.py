from src.domain.data_structures.policy_decision import PolicyDecision
from src.domain.data_structures.step_action import StepAction
from src.domain.data_structures.step_state import StepState
from src.domain.data_structures.thinking_mode import ThinkingMode
from src.domain.ports.outbound.switching_policy import SwitchingPolicyOutboundPort


class SoftThinkingPolicy(SwitchingPolicyOutboundPort):
    def __init__(
        self,
        inject_token_ids: list[int],
        forced_answer_token_limit: int,
        entropy_threshold: float,
        min_confident_steps: int,
        think_end_token_id: int | None = None,
    ) -> None:
        assert forced_answer_token_limit >= 1
        assert entropy_threshold > 0.0
        assert min_confident_steps >= 1

        self.inject_token_ids = list(inject_token_ids)
        self.reserved_steps = (
            len(self.inject_token_ids) + forced_answer_token_limit
            if self.inject_token_ids
            else 0
        )
        self.entropy_threshold = entropy_threshold
        self.min_confident_steps = min_confident_steps
        self.think_end_token_id = think_end_token_id
        self.consecutive_low_entropy_steps = 0
        self.has_switched_to_explicit = False

    def reset(self) -> None:
        self.consecutive_low_entropy_steps = 0
        self.has_switched_to_explicit = False

    def decide(self, state: StepState) -> PolicyDecision:
        assert self.reserved_steps < state.max_steps

        if self.has_switched_to_explicit:
            return PolicyDecision(
                mode=ThinkingMode.EXPLICIT,
                action=StepAction.SAMPLE_TOKEN,
                inject_token_ids=[],
            )

        if state.entropy < self.entropy_threshold:
            self.consecutive_low_entropy_steps += 1
        else:
            self.consecutive_low_entropy_steps = 0

        is_natural_think_end = (
            self.think_end_token_id is not None
            and state.most_probable_token_id == self.think_end_token_id
        )
        is_cold_stop_triggered = (
            self.consecutive_low_entropy_steps >= self.min_confident_steps
        )
        is_budget_exhausted = state.step > state.max_steps - self.reserved_steps

        if is_natural_think_end or is_cold_stop_triggered or is_budget_exhausted:
            self.has_switched_to_explicit = True
            if self.inject_token_ids:
                return PolicyDecision(
                    mode=ThinkingMode.EXPLICIT,
                    action=StepAction.INJECT_TOKENS,
                    inject_token_ids=list(self.inject_token_ids),
                )
            return PolicyDecision(
                mode=ThinkingMode.EXPLICIT,
                action=StepAction.SAMPLE_TOKEN,
                inject_token_ids=[],
            )

        return PolicyDecision(
            mode=ThinkingMode.LATENT,
            action=StepAction.RUN_LATENT_STEPPER,
            inject_token_ids=[],
        )
