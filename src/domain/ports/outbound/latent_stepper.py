from abc import ABC, abstractmethod

from src.domain.data_structures.step_state import StepState
from src.domain.interfaces.data_payload import DataPayload


class LatentStepperOutboundPort(ABC):
    """Tính vector ẩn cho bước tiếp theo (Soft, Stochastic)."""

    def reset(self) -> None:
        pass

    @abstractmethod
    def compute_next_embed(self, state: StepState) -> DataPayload:
        pass
