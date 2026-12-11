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
        entropy_threshold: float,
        inject_token_ids: list[int],
        forced_answer_token_limit: int,
    ) -> None:
        assert max_candidate_tokens >= 2
        assert 0.0 <= entropy_threshold <= 1.0
        assert forced_answer_token_limit >= 1

        self.data_ops = data_ops
        self.max_candidate_tokens = max_candidate_tokens
        self.entropy_threshold = entropy_threshold
        self.inject_token_ids = list(inject_token_ids)
        self.reserved_steps = (
            len(self.inject_token_ids) + forced_answer_token_limit
            if self.inject_token_ids
            else 0
        )
        self.has_forced_budget_exit = False

    def reset(self) -> None:
        self.has_forced_budget_exit = False

    def decide(self, state: StepState) -> PolicyDecision:
        assert self.reserved_steps < state.max_steps

        if (
            self.inject_token_ids
            and not self.has_forced_budget_exit
            and state.step > state.max_steps - self.reserved_steps
        ):
            self.has_forced_budget_exit = True
            return PolicyDecision(
                mode=ThinkingMode.EXPLICIT,
                action=StepAction.INJECT_TOKENS,
                inject_token_ids=list(self.inject_token_ids),
            )

        if self.has_forced_budget_exit:
            return PolicyDecision(
                mode=ThinkingMode.EXPLICIT,
                action=StepAction.SAMPLE_TOKEN,
                inject_token_ids=[],
            )

        normalized_entropy = self.data_ops.compute_normalized_candidate_entropy(
            logits=state.logits,
            max_candidate_tokens=self.max_candidate_tokens,
        )

        if normalized_entropy < self.entropy_threshold:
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
