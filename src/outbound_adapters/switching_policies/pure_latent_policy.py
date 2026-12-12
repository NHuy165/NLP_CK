from src.domain.data_structures.policy_decision import PolicyDecision
from src.domain.data_structures.step_action import StepAction
from src.domain.data_structures.step_state import StepState
from src.domain.data_structures.thinking_mode import ThinkingMode
from src.domain.ports.outbound.switching_policy import SwitchingPolicyOutboundPort


class PureLatentPolicy(SwitchingPolicyOutboundPort):
    def __init__(
        self,
        think_end_inject_token_ids: list[int],
        forced_answer_inject_token_ids: list[int],
        forced_answer_token_limit: int,
        think_end_token_id: int | None,
    ) -> None:
        assert forced_answer_token_limit >= 1

        self.think_end_inject_token_ids = list(think_end_inject_token_ids)
        self.forced_answer_inject_token_ids = list(forced_answer_inject_token_ids)
        self.reserved_steps = (
            len(self.forced_answer_inject_token_ids) + forced_answer_token_limit
            if self.forced_answer_inject_token_ids
            else 0
        )
        self.think_end_token_id = think_end_token_id
        self.has_switched_to_explicit = False
        self.has_forced_budget_exit = False

    def reset(self) -> None:
        self.has_switched_to_explicit = False
        self.has_forced_budget_exit = False

    def decide(self, state: StepState) -> PolicyDecision:
        assert self.reserved_steps < state.max_steps

        if self.has_switched_to_explicit:
            return PolicyDecision(
                mode=ThinkingMode.EXPLICIT,
                action=StepAction.SAMPLE_TOKEN,
                inject_token_ids=[],
            )

        if (
            self.forced_answer_inject_token_ids
            and not self.has_forced_budget_exit
            and state.step > state.max_steps - self.reserved_steps
        ):
            self.has_switched_to_explicit = True
            self.has_forced_budget_exit = True
            return PolicyDecision(
                mode=ThinkingMode.EXPLICIT,
                action=StepAction.INJECT_TOKENS,
                inject_token_ids=list(self.forced_answer_inject_token_ids),
            )

        is_natural_think_end = (
            self.think_end_token_id is not None
            and state.most_probable_token_id == self.think_end_token_id
        )
        if is_natural_think_end:
            self.has_switched_to_explicit = True
            if self.think_end_inject_token_ids:
                return PolicyDecision(
                    mode=ThinkingMode.EXPLICIT,
                    action=StepAction.INJECT_TOKENS,
                    inject_token_ids=list(self.think_end_inject_token_ids),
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
