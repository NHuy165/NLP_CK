from abc import ABC, abstractmethod

from src.domain.data_structures.step_state import StepState
from src.domain.data_structures.thinking_mode import ThinkingMode


class SwitchingPolicyOutboundPort(ABC):
    """Luật chuyển đổi giữa Explicit và Latent (SwiReasoning, SeLaR, Baselines)."""

    @abstractmethod
    def reset(self) -> None:
        pass

    @abstractmethod
    def decide(self, state: StepState) -> ThinkingMode:
        pass
