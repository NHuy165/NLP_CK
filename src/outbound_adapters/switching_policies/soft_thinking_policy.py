from src.domain.data_structures.policy_decision import PolicyDecision
from src.domain.data_structures.step_action import StepAction
from src.domain.data_structures.step_state import StepState
from src.domain.data_structures.thinking_mode import ThinkingMode
from src.domain.ports.outbound.data_ops import DataOpsOutboundPort
from src.domain.ports.outbound.switching_policy import SwitchingPolicyOutboundPort


class SoftThinkingPolicy(SwitchingPolicyOutboundPort):
    def __init__(
        self,
        think_end_inject_token_ids: list[int],
        forced_answer_inject_token_ids: list[int],
        forced_answer_token_limit: int,
        entropy_threshold: float,
        min_confident_steps: int,
        think_end_token_id: int | None,
        data_ops: DataOpsOutboundPort,
        temperature: float,
    ) -> None:
        assert forced_answer_token_limit >= 1
        assert entropy_threshold > 0.0
        assert temperature > 0.0
        assert min_confident_steps >= 1

        self.think_end_inject_token_ids = list(think_end_inject_token_ids)
        self.forced_answer_inject_token_ids = list(forced_answer_inject_token_ids)
        self.reserved_steps = (
            len(self.forced_answer_inject_token_ids) + forced_answer_token_limit
            if self.forced_answer_inject_token_ids
            else 0
        )
        self.entropy_threshold = entropy_threshold
        self.min_confident_steps = min_confident_steps
        self.think_end_token_id = think_end_token_id
        self.data_ops = data_ops
        self.temperature = temperature
        self.consecutive_low_entropy_steps = 0
        self.has_switched_to_explicit = False
        self.has_forced_budget_exit = False

    def reset(self) -> None:
        self.consecutive_low_entropy_steps = 0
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

        step_entropy = self.data_ops.compute_entropy(
            logits=state.logits,
            temperature=self.temperature,
        )
        if step_entropy < self.entropy_threshold:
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

        if is_natural_think_end or is_cold_stop_triggered:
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
