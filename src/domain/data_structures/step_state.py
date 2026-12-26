from dataclasses import dataclass

from src.domain.data_structures.thinking_mode import ThinkingMode
from src.domain.interfaces.data_payload import DataPayload


@dataclass
class StepState:
    step: int
    max_steps: int
    logits: DataPayload
    entropy: float
    most_probable_token_id: int
    current_mode: ThinkingMode | None
    is_mode_switched: bool
    dwell_steps: int
    last_token_id: int | None
    latent_representative_token_id: int | None = None
    normalized_entropy: float | None = None
    recent_explicit_token_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.current_mode is None and self.step != 1:
            raise ValueError("current_mode is required after the first step.")
        if self.normalized_entropy is not None and not 0.0 <= self.normalized_entropy <= 1.0:
            raise ValueError("normalized_entropy must be in [0, 1].")
