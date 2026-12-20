from src.domain.data_structures.policy_decision import PolicyDecision
from src.domain.data_structures.step_action import StepAction
from src.domain.data_structures.step_state import StepState
from src.domain.data_structures.thinking_mode import ThinkingMode
from src.domain.ports.outbound.switching_policy import SwitchingPolicyOutboundPort


class ZeroShotPolicy(SwitchingPolicyOutboundPort):
    def __init__(
        self,
        inject_token_ids: list[int],
        forced_answer_token_limit: int,
    ) -> None:
        if forced_answer_token_limit < 1:
            raise ValueError("forced_answer_token_limit must be at least 1.")
        self.inject_token_ids = list(inject_token_ids)
        self.total_allowed_steps = (
            len(self.inject_token_ids) + forced_answer_token_limit
        )

    def reset(self) -> None:
        pass

    def decide(self, state: StepState) -> PolicyDecision:
        if self.total_allowed_steps > state.max_steps:
            raise ValueError("Zero-shot direct-answer budget exceeds max_steps.")

        if state.step == 1 and self.inject_token_ids:
            return PolicyDecision(
                mode=ThinkingMode.EXPLICIT,
                action=StepAction.INJECT_TOKENS,
                inject_token_ids=list(self.inject_token_ids),
            )

        stop_after_action = (
            "ZERO_SHOT_TOKEN_LIMIT"
            if state.step == self.total_allowed_steps
            else None
        )
        metadata = (
            {"stop_after_action": stop_after_action}
            if stop_after_action is not None
            else {}
        )
        return PolicyDecision(
            mode=ThinkingMode.EXPLICIT,
            action=StepAction.SAMPLE_TOKEN,
            inject_token_ids=[],
            metadata=metadata,
        )
