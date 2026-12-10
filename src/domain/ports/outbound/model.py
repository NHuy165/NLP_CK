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
    def embed_tokens(self, token_ids: DataPayload) -> DataPayload:
        pass

    @abstractmethod
    def forward_tokens(
        self, token_ids: DataPayload, past_context: DataPayload | None = None
    ) -> tuple[DataPayload, DataPayload]:
        """
        Trả về logits dự đoán từ tiếp theo và past_context được cập nhật.
        """
        pass

    @abstractmethod
    def forward_embeds(
        self, token_embeds: DataPayload, past_context: DataPayload | None = None
    ) -> tuple[DataPayload, DataPayload]:
        pass

    @abstractmethod
    def is_stop_token(self, token_id: int) -> bool:
        pass
