from dataclasses import dataclass, field

from src.domain.data_structures.step_action import StepAction
from src.domain.data_structures.thinking_mode import ThinkingMode


@dataclass(frozen=True)
class PolicyDecision:
    mode: ThinkingMode
    action: StepAction
    inject_token_ids: list[int]
    queue_token_ids: list[int] = field(default_factory=list)
    stop_reason: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.action == StepAction.INJECT_TOKENS:
            if self.mode != ThinkingMode.EXPLICIT:
                raise ValueError("Token injection requires EXPLICIT mode.")
            if not self.inject_token_ids:
                raise ValueError("INJECT_TOKENS requires at least one token ID.")
            if self.queue_token_ids:
                raise ValueError("Use either immediate or queued injection, not both.")
        elif self.inject_token_ids:
            raise ValueError("inject_token_ids is only valid for INJECT_TOKENS.")
        if self.action == StepAction.STOP and not self.stop_reason:
            raise ValueError("STOP decisions must provide a stop_reason.")
        if self.action != StepAction.STOP and self.stop_reason is not None:
            raise ValueError("stop_reason is only valid for STOP decisions.")
