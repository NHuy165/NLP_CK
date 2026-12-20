from src.domain.data_structures.policy_decision import PolicyDecision
from src.domain.data_structures.step_action import StepAction
from src.domain.data_structures.step_state import StepState
from src.domain.data_structures.thinking_mode import ThinkingMode
from src.domain.ports.outbound.switching_policy import SwitchingPolicyOutboundPort


class PureExplicitPolicy(SwitchingPolicyOutboundPort):
    def __init__(
        self,
        inject_token_ids: list[int],
        forced_answer_token_limit: int,
        think_end_token_id: int | None,
    ) -> None:
        if forced_answer_token_limit < 1:
            raise ValueError("forced_answer_token_limit must be at least 1.")
        self.inject_token_ids = list(inject_token_ids)
        self.forced_answer_token_limit = forced_answer_token_limit
        self.think_end_token_id = think_end_token_id
        self.reserved_steps = (
            len(self.inject_token_ids) + forced_answer_token_limit
            if self.inject_token_ids
            else 0
        )
        self.has_injected = False
        self.has_exited_thinking = False

    def reset(self) -> None:
        self.has_injected = False
        self.has_exited_thinking = False

    def decide(self, state: StepState) -> PolicyDecision:
        if self.reserved_steps >= state.max_steps:
            raise ValueError("Forced-answer budget must be smaller than max_steps.")

        if (
            self.think_end_token_id is not None
            and state.last_token_id == self.think_end_token_id
        ):
            self.has_exited_thinking = True

        if (
            self.inject_token_ids
            and not self.has_injected
            and not self.has_exited_thinking
            and state.step > state.max_steps - self.reserved_steps
        ):
            self.has_injected = True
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

        return PolicyDecision(
            mode=ThinkingMode.EXPLICIT,
            action=StepAction.SAMPLE_TOKEN,
            inject_token_ids=[],
        )
