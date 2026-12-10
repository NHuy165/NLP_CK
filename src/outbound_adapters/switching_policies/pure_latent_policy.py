from src.domain.data_structures.policy_decision import PolicyDecision
from src.domain.data_structures.step_state import StepState
from src.domain.data_structures.thinking_mode import ThinkingMode
from src.domain.ports.outbound.switching_policy import SwitchingPolicyOutboundPort


class PureLatentPolicy(SwitchingPolicyOutboundPort):
    def __init__(
        self,
        max_latent_steps: int,
        inject_token_ids: list[int],
        forced_answer_token_limit: int,
    ) -> None:
        self.max_latent_steps = max_latent_steps
        self.inject_token_ids = list(inject_token_ids)
        self.forced_answer_token_limit = forced_answer_token_limit
        self.has_injected = False

    def reset(self) -> None:
        self.has_injected = False

    def decide(self, state: StepState) -> PolicyDecision:
        if state.step <= self.max_latent_steps:
            return PolicyDecision(mode=ThinkingMode.LATENT)

        if self.inject_token_ids and not self.has_injected:
            self.has_injected = True
            return PolicyDecision(
                mode=ThinkingMode.INJECT,
                inject_token_ids=list(self.inject_token_ids),
            )

        total_allowed_steps = (
            self.max_latent_steps
            + len(self.inject_token_ids)
            + self.forced_answer_token_limit
        )
        if state.step > total_allowed_steps:
            return PolicyDecision(mode=ThinkingMode.STOP)

        return PolicyDecision(mode=ThinkingMode.EXPLICIT)
