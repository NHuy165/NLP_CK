from abc import ABC, abstractmethod

from src.domain.interfaces.data_payload import DataPayload


class DataOpsOutboundPort(ABC):
    @abstractmethod
    def sample_token(
        self, logits: DataPayload, *args, **kwargs
    ) -> tuple[int, DataPayload]:
        """Trả về (token_id, token_embedding)."""
        pass

    @abstractmethod
    def compute_entropy(self, logits: DataPayload, top_k: int | None = None) -> float:
        pass

    @abstractmethod
    def is_stop_token(self, token_id: int) -> bool:
        pass
