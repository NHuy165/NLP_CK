from src.domain.data_structures.policy_decision import PolicyDecision
from src.domain.data_structures.step_state import StepState
from src.domain.data_structures.thinking_mode import ThinkingMode
from src.domain.ports.outbound.switching_policy import SwitchingPolicyOutboundPort


class PureExplicitPolicy(SwitchingPolicyOutboundPort):
    def __init__(
        self,
        inject_token_ids: list[int],
        forced_answer_token_limit: int,
    ) -> None:
        self.inject_token_ids = list(inject_token_ids)
        self.max_answer_tokens = forced_answer_token_limit
        self.has_injected = False

    def reset(self) -> None:
        self.has_injected = False

    def decide(self, state: StepState) -> PolicyDecision:
        if state.step > state.max_steps:
            return PolicyDecision(mode=ThinkingMode.STOP)

        if self.inject_token_ids and not self.has_injected:
            reserved_steps = len(self.inject_token_ids) + self.max_answer_tokens
            if state.step > state.max_steps - reserved_steps:
                self.has_injected = True
                return PolicyDecision(
                    mode=ThinkingMode.INJECT,
                    inject_token_ids=list(self.inject_token_ids),
                )

        return PolicyDecision(mode=ThinkingMode.EXPLICIT)
