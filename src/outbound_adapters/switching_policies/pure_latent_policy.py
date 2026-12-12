from src.domain.data_structures.policy_decision import PolicyDecision
from src.domain.data_structures.step_action import StepAction
from src.domain.data_structures.step_state import StepState
from src.domain.data_structures.thinking_mode import ThinkingMode
from src.domain.ports.outbound.switching_policy import SwitchingPolicyOutboundPort


class PureLatentPolicy(SwitchingPolicyOutboundPort):
    def __init__(
        self,
        inject_token_ids: list[int],
        forced_answer_token_limit: int,
    ) -> None:
        assert forced_answer_token_limit >= 1
        self.inject_token_ids = list(inject_token_ids)
        self.reserved_steps = (
            len(self.inject_token_ids) + forced_answer_token_limit
            if self.inject_token_ids
            else 0
        )
        self.has_injected = False

    def reset(self) -> None:
        self.has_injected = False

    def decide(self, state: StepState) -> PolicyDecision:
        assert self.reserved_steps < state.max_steps

        if (
            self.inject_token_ids
            and not self.has_injected
            and state.step > state.max_steps - self.reserved_steps
        ):
            self.has_injected = True
            return PolicyDecision(
                mode=ThinkingMode.EXPLICIT,
                action=StepAction.INJECT_TOKENS,
                inject_token_ids=list(self.inject_token_ids),
            )

        if state.step > state.max_steps - self.reserved_steps:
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
