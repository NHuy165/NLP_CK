from abc import ABC, abstractmethod

from src.domain.interfaces.data_payload import DataPayload


class DataOpsOutboundPort(ABC):
    @abstractmethod
    def sample_token(self, logits: DataPayload, *args, **kwargs) -> int:
        pass

    @abstractmethod
    def compute_entropy(self, logits: DataPayload, top_k: int | None = None) -> float:
        pass

    @abstractmethod
    def tokens_to_payload(self, token_ids: list[int]) -> DataPayload:
        pass
