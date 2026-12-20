from abc import ABC, abstractmethod

from src.domain.interfaces.data_payload import DataPayload


class DataOpsOutboundPort(ABC):
    @abstractmethod
    def sample_token(
        self,
        logits: DataPayload,
        temperature: float,
        max_candidate_tokens: int,
        cumulative_prob_threshold: float,
        min_p: float = 0.0,
    ) -> int:
        """
        Nhận vào logits, đổi logits thành probabilities và bốc thăm ra 1 ID dựa vào probabilities.
        """
        pass

    @abstractmethod
    def compute_entropy(
        self,
        logits: DataPayload,
        temperature: float,
    ) -> float:
        """
        Nhận vào logits, đổi logits thành probabilities và tính entropy.
        """
        pass

    @abstractmethod
    def compute_categorical_kl(
        self,
        input_logits: DataPayload,
        output_logits: DataPayload,
        temperature: float,
    ) -> float:
        """Compute D_KL(softmax(input_logits/T) || softmax(output_logits/T))."""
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
        """
        Nhận vào logits, đổi logits thành probabilities và loại bỏ những từ quá vô lí. Trả về trọng số và các IDs được chọn.
        """
        pass

    @abstractmethod
    def compute_weighted_embedding(
        self,
        weights: DataPayload,
        embeds: DataPayload,
    ) -> DataPayload:
        """
        Trộn các vector với weight tương ứng (dựa trên probabilities) thành một vector duy nhất.
        """
        pass

    @abstractmethod
    def sample_gumbel_softmax_weights(
        self,
        weights: DataPayload,
        gumbel_temperature: float,
    ) -> DataPayload:
        """
        Áp dụng Gumbel-Softmax lên vector xác suất weights với nhiệt độ gumbel_temperature.
        """
        pass

    @abstractmethod
    def sample_dirichlet_weights(
        self,
        weights: DataPayload,
        concentration_scale: float,
    ) -> DataPayload:
        """
        Lấy mẫu trọng số mới từ phân phối Dirichlet(concentration_scale * weights).
        """
        pass

    @abstractmethod
    def compute_normalized_candidate_entropy(
        self,
        logits: DataPayload,
        max_candidate_tokens: int,
        temperature: float,
    ) -> float:
        """
        Tính Shannon entropy chuẩn hóa về [0, 1] trên tập max_candidate_tokens có xác suất cao nhất (sau khi chia temperature).
        """
        pass

    @abstractmethod
    def apply_contrastive_regularization(
        self,
        soft_embedding: DataPayload,
        dominant_embedding: DataPayload,
        normalized_entropy: float,
    ) -> DataPayload:
        """
        Đẩy soft_embedding ra xa dominant_embedding theo tỷ lệ normalized_entropy.
        """
        pass

    @abstractmethod
    def blend_embeddings(
        self,
        primary_embed: DataPayload,
        signal_embed: DataPayload,
        primary_weight: float,
    ) -> DataPayload:
        pass
