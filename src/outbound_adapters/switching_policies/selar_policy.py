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
        temperature: float,
        entropy_threshold: float,
        inject_token_ids: list[int],
        forced_answer_token_limit: int,
        think_end_token_id: int | None,
    ) -> None:
        assert max_candidate_tokens >= 2
        assert temperature > 0.0
        assert 0.0 <= entropy_threshold <= 1.0
        assert forced_answer_token_limit >= 1

        self.data_ops = data_ops
        self.max_candidate_tokens = max_candidate_tokens
        self.temperature = temperature
        self.entropy_threshold = entropy_threshold
        self.inject_token_ids = list(inject_token_ids)
        self.reserved_steps = (
            len(self.inject_token_ids) + forced_answer_token_limit
            if self.inject_token_ids
            else 0
        )
        self.think_end_token_id = think_end_token_id
        self.has_forced_budget_exit = False
        self.has_exited_thinking = False

    def reset(self) -> None:
        self.has_forced_budget_exit = False
        self.has_exited_thinking = False

    def decide(self, state: StepState) -> PolicyDecision:
        assert self.reserved_steps < state.max_steps

        if (
            self.think_end_token_id is not None
            and state.last_token_id == self.think_end_token_id
        ):
            self.has_exited_thinking = True

        if (
            self.inject_token_ids
            and not self.has_forced_budget_exit
            and not self.has_exited_thinking
            and state.step > state.max_steps - self.reserved_steps
        ):
            self.has_forced_budget_exit = True
            self.has_exited_thinking = True
            return PolicyDecision(
                mode=ThinkingMode.EXPLICIT,
                action=StepAction.INJECT_TOKENS,
                inject_token_ids=list(self.inject_token_ids),
            )

        if self.has_forced_budget_exit or self.has_exited_thinking:
            return PolicyDecision(
                mode=ThinkingMode.EXPLICIT,
                action=StepAction.SAMPLE_TOKEN,
                inject_token_ids=[],
            )

        if (
            self.think_end_token_id is not None
            and state.most_probable_token_id == self.think_end_token_id
        ):
            return PolicyDecision(
                mode=ThinkingMode.EXPLICIT,
                action=StepAction.SAMPLE_TOKEN,
                inject_token_ids=[],
            )

        normalized_entropy = self.data_ops.compute_normalized_candidate_entropy(
            logits=state.logits,
            max_candidate_tokens=self.max_candidate_tokens,
            temperature=self.temperature,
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
