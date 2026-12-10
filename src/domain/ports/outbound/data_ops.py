from abc import ABC, abstractmethod

from src.domain.interfaces.data_payload import DataPayload


class DataOpsOutboundPort(ABC):
    @abstractmethod
    def sample_token(self, logits: DataPayload, *args, **kwargs) -> int:
        pass

    @abstractmethod
    def compute_entropy(
        self, logits: DataPayload, max_candidates: int | None = None
    ) -> float:
        pass

    @abstractmethod
    def tokens_to_payload(self, token_ids: list[int]) -> DataPayload:
        pass

    @abstractmethod
    def extract_concept_candidates(
        self,
        logits: DataPayload,
        temperature: float,
        max_candidate_tokens: int,
        cumulative_prob_threshold: float,
    ) -> tuple[DataPayload, DataPayload]:
        pass

    @abstractmethod
    def compute_weighted_embedding(
        self,
        weights: DataPayload,
        embeds: DataPayload,
    ) -> DataPayload:
        pass
