from abc import ABC, abstractmethod
from typing import Any

from src.domain.data_structures.generation_output import GenerationOutput


class InferenceEngineInboundPort(ABC):
    @abstractmethod
    def generate(self, prompt: str, *args: Any, **kwargs: Any) -> GenerationOutput:
        pass
