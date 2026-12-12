from abc import ABC, abstractmethod


class AnswerExtractor(ABC):
    @abstractmethod
    def extract(self, answer_segment: str) -> str | None:
        pass
