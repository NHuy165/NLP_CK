from dataclasses import dataclass

from src.domain.data_structures.step_action import StepAction
from src.domain.data_structures.thinking_mode import ThinkingMode


@dataclass(frozen=True)
class PolicyDecision:
    mode: ThinkingMode
    action: StepAction
    inject_token_ids: list[int]

    def __post_init__(self) -> None:
        if self.action == StepAction.INJECT_TOKENS:
            assert self.mode == ThinkingMode.EXPLICIT
            assert len(self.inject_token_ids) >= 1
        else:
            assert len(self.inject_token_ids) == 0
