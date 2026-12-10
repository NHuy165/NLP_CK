from abc import ABC, abstractmethod

from src.domain.interfaces.data_payload import DataPayload


class ModelOutboundPort(ABC):
    """Giao tiếp với LLM (Tokenizer, Prefill, Forward step)."""

    @abstractmethod
    def encode(self, text: str) -> DataPayload:
        pass

    @abstractmethod
    def decode(self, token_ids: list[int]) -> str:
        pass

    @abstractmethod
    def forward_ids(
        self, input_ids: DataPayload, kv_cache: DataPayload | None = None
    ) -> tuple[DataPayload, DataPayload]:
        """Trả về (logits, updated_kv_cache)."""
        pass

    @abstractmethod
    def forward_embeds(
        self, inputs_embeds: DataPayload, kv_cache: DataPayload | None = None
    ) -> tuple[DataPayload, DataPayload]:
        """Trả về (logits, updated_kv_cache)."""
        pass
