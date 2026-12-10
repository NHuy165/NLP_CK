from dataclasses import dataclass, field
from typing import Any

from src.domain.data_structures.thinking_mode import ThinkingMode
from src.domain.interfaces.data_payload import DataPayload


@dataclass
class StepState:
    step_idx: int
    logits: DataPayload
    current_mode: ThinkingMode
    explicit_tokens_count: int
    latent_steps_count: int
    dwell_steps: int = 0  # Delta t: số bước liên tiếp giữ nguyên mode hiện tại
    switch_count: int = 0  # C: tổng số lần chuyển mode
    hidden_state: DataPayload | None = None
    history: dict[str, Any] = field(default_factory=dict)
