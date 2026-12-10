from abc import ABC, abstractmethod

from src.domain.data_structures.generation_input import GenerationInput
from src.domain.data_structures.generation_output import GenerationOutput


class InferenceEngineInboundPort(ABC):
    @abstractmethod
    def generate(self, generation_input: GenerationInput) -> GenerationOutput:
        pass
