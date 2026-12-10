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
        """
        Chuyển từ token ids sang vector embeddings.
        """
        pass

    @abstractmethod
    def forward_tokens(
        self, token_ids: DataPayload, past_context: DataPayload | None = None
    ) -> tuple[DataPayload, DataPayload]:
        """
        Nhận token IDs, embed thành vector embeddings, sau đó đưa qua toàn bộ tầng Tranformer cập nhật past_context, và chấm điểm toàn bộ từ điển cho ra logits mới.
        """
        pass

    @abstractmethod
    def forward_embeds(
        self, token_embeds: DataPayload, past_context: DataPayload | None = None
    ) -> tuple[DataPayload, DataPayload]:
        """
        Tương tự như forward_tokens nhưng bỏ qua bước embed đầu và nhận vào vector embeddings sẵn.
        """
        pass

    @abstractmethod
    def is_stop_token(self, token_id: int) -> bool:
        pass
