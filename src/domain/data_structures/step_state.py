from dataclasses import dataclass

from src.domain.data_structures.thinking_mode import ThinkingMode
from src.domain.interfaces.data_payload import DataPayload


@dataclass
class StepState:
    step: int
    max_steps: int
    logits: DataPayload
    entropy: float
    current_mode: ThinkingMode | None
    is_mode_switched: bool = False
    dwell_steps: int = 0
    last_token_id: int | None = None

    def __post_init__(self) -> None:
        assert self.current_mode is not None or self.step == 1
