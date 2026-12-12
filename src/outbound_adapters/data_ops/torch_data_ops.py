import torch
from torch.distributions import Dirichlet

from src.data_payload.torch_data_payload import TorchDataPayload
from src.domain.interfaces.data_payload import DataPayload
from src.domain.ports.outbound.data_ops import DataOpsOutboundPort


class TorchDataOps(DataOpsOutboundPort):
    def __init__(
        self,
        device: torch.device | str,
        prob_dtype: torch.dtype,
    ) -> None:
        self.device = torch.device(device)
        self.prob_dtype = prob_dtype

    def sample_token(
        self,
        logits: DataPayload,
        temperature: float,
        max_candidate_tokens: int,
        cumulative_prob_threshold: float,
    ) -> int:
        assert isinstance(logits, TorchDataPayload)
        assert temperature >= 0.0
        assert max_candidate_tokens >= 1
        assert 0.0 < cumulative_prob_threshold <= 1.0

        logits_1d = logits.as_tensor()
        assert logits_1d.ndim == 1

        if temperature == 0.0 or max_candidate_tokens == 1:
            return int(torch.argmax(logits_1d).item())

        probs, token_ids = self._select_truncated_distribution(
            logits_1d=logits_1d.to(dtype=self.prob_dtype),
            temperature=temperature,
            max_candidate_tokens=max_candidate_tokens,
            cumulative_prob_threshold=cumulative_prob_threshold,
        )
        sampled_idx = int(torch.multinomial(probs, num_samples=1).item())
        return int(token_ids[sampled_idx].item())

    def compute_entropy(
        self,
        logits: DataPayload,
        temperature: float,
    ) -> float:
        assert isinstance(logits, TorchDataPayload)
        assert temperature > 0.0
        logits_1d = logits.as_tensor()
        assert logits_1d.ndim == 1

        scaled_logits = logits_1d.to(dtype=self.prob_dtype) / temperature
        log_probs = torch.log_softmax(scaled_logits, dim=-1)
        probs = torch.exp(log_probs)
        terms = torch.where(probs > 0, probs * log_probs, torch.zeros_like(probs))
        entropy = -terms.sum()
        return float(entropy.item())

    def tokens_to_payload(self, token_ids: list[int]) -> DataPayload:
        assert len(token_ids) >= 1
        tensor = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        return TorchDataPayload(data=tensor)

    def extract_concept_candidates(
        self,
        logits: DataPayload,
        temperature: float,
        max_candidate_tokens: int,
        cumulative_prob_threshold: float,
    ) -> tuple[DataPayload, DataPayload]:
        assert isinstance(logits, TorchDataPayload)
        assert temperature > 0.0
        assert max_candidate_tokens >= 1
        assert 0.0 < cumulative_prob_threshold <= 1.0

        logits_1d = logits.as_tensor()
        assert logits_1d.ndim == 1

        probs, token_ids = self._select_truncated_distribution(
            logits_1d=logits_1d.to(dtype=self.prob_dtype),
            temperature=temperature,
            max_candidate_tokens=max_candidate_tokens,
            cumulative_prob_threshold=cumulative_prob_threshold,
        )
        return TorchDataPayload(data=probs), TorchDataPayload(data=token_ids)

    def compute_weighted_embedding(
        self,
        weights: DataPayload,
        embeds: DataPayload,
    ) -> DataPayload:
        assert isinstance(weights, TorchDataPayload)
        assert isinstance(embeds, TorchDataPayload)

        weight_tensor = weights.as_tensor()
        embed_tensor = embeds.as_tensor()
        assert weight_tensor.ndim == 1
        assert embed_tensor.ndim == 2
        assert weight_tensor.shape[0] == embed_tensor.shape[0]

        weighted = torch.matmul(
            weight_tensor.to(
                device=embed_tensor.device, dtype=self.prob_dtype
            ).unsqueeze(0),
            embed_tensor.to(dtype=self.prob_dtype),
        )
        next_embed = weighted.unsqueeze(0).to(dtype=embed_tensor.dtype)
        return TorchDataPayload(data=next_embed)

    def blend_embeddings(
        self,
        primary_embed: DataPayload,
        signal_embed: DataPayload,
        primary_weight: float,
    ) -> DataPayload:
        assert isinstance(primary_embed, TorchDataPayload)
        assert isinstance(signal_embed, TorchDataPayload)
        assert 0.0 <= primary_weight <= 1.0

        primary_tensor = primary_embed.as_tensor()
        signal_tensor = signal_embed.as_tensor().to(
            device=primary_tensor.device,
            dtype=primary_tensor.dtype,
        )
        assert primary_tensor.shape == signal_tensor.shape

        blended = primary_weight * primary_tensor.to(dtype=self.prob_dtype) + (
            1.0 - primary_weight
        ) * signal_tensor.to(dtype=self.prob_dtype)
        return TorchDataPayload(data=blended.to(dtype=primary_tensor.dtype))

    def sample_gumbel_softmax_weights(
        self,
        weights: DataPayload,
        gumbel_temperature: float,
    ) -> DataPayload:
        assert isinstance(weights, TorchDataPayload)
        assert gumbel_temperature > 0.0

        probs = weights.as_tensor().to(dtype=self.prob_dtype)
        assert probs.ndim == 1

        if probs.shape[0] == 1:
            return TorchDataPayload(data=torch.ones_like(probs))

        eps = torch.finfo(self.prob_dtype).eps
        uniform = torch.rand_like(probs).clamp(min=eps, max=1.0 - eps)
        gumbel_noise = -torch.log(-torch.log(uniform))
        log_probs = torch.log(probs.clamp(min=eps))
        perturbed = torch.softmax(
            (log_probs + gumbel_noise) / gumbel_temperature,
            dim=-1,
        )
        return TorchDataPayload(data=perturbed)

    def sample_dirichlet_weights(
        self,
        weights: DataPayload,
        concentration_scale: float,
    ) -> DataPayload:
        assert isinstance(weights, TorchDataPayload)
        assert concentration_scale > 0.0

        probs = weights.as_tensor().to(dtype=self.prob_dtype)
        assert probs.ndim == 1

        if probs.shape[0] == 1:
            return TorchDataPayload(data=torch.ones_like(probs))

        eps = torch.finfo(self.prob_dtype).eps
        concentration = (probs * concentration_scale).clamp(min=eps)
        sampled = Dirichlet(concentration).sample()
        return TorchDataPayload(data=sampled)

    def compute_normalized_candidate_entropy(
        self,
        logits: DataPayload,
        max_candidate_tokens: int,
        temperature: float,
    ) -> float:
        assert isinstance(logits, TorchDataPayload)
        assert max_candidate_tokens >= 2
        assert temperature > 0.0

        logits_1d = logits.as_tensor()
        assert logits_1d.ndim == 1

        effective_candidates = min(max_candidate_tokens, logits_1d.shape[0])
        scaled_logits = logits_1d.to(dtype=self.prob_dtype) / temperature
        top_logits, _ = torch.topk(
            scaled_logits,
            k=effective_candidates,
            dim=-1,
        )
        log_probs = torch.log_softmax(top_logits, dim=-1)
        probs = torch.exp(log_probs)
        terms = torch.where(probs > 0, probs * log_probs, torch.zeros_like(probs))
        entropy = -terms.sum()

        max_entropy = torch.log(
            torch.tensor(
                float(effective_candidates),
                dtype=self.prob_dtype,
                device=logits_1d.device,
            )
        )
        normalized_entropy = torch.clamp(entropy / max_entropy, min=0.0, max=1.0)
        return float(normalized_entropy.item())

    def apply_contrastive_regularization(
        self,
        soft_embedding: DataPayload,
        dominant_embedding: DataPayload,
        normalized_entropy: float,
    ) -> DataPayload:
        assert isinstance(soft_embedding, TorchDataPayload)
        assert isinstance(dominant_embedding, TorchDataPayload)
        assert 0.0 <= normalized_entropy <= 1.0

        soft_tensor = soft_embedding.as_tensor()
        dominant_tensor = dominant_embedding.as_tensor().to(
            device=soft_tensor.device,
            dtype=soft_tensor.dtype,
        )
        assert soft_tensor.ndim == 3 and soft_tensor.shape[0] == 1
        assert soft_tensor.shape == dominant_tensor.shape

        soft_fp = soft_tensor.to(dtype=self.prob_dtype)
        dominant_fp = dominant_tensor.to(dtype=self.prob_dtype)

        regularized_embedding = soft_fp + normalized_entropy * (soft_fp - dominant_fp)
        return TorchDataPayload(data=regularized_embedding.to(dtype=soft_tensor.dtype))

    def _select_truncated_distribution(
        self,
        logits_1d: torch.Tensor,
        temperature: float,
        max_candidate_tokens: int,
        cumulative_prob_threshold: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scaled_logits = logits_1d / temperature
        vocab_size = scaled_logits.shape[0]
        effective_k = min(max_candidate_tokens, vocab_size)

        top_logits, top_indices = torch.topk(scaled_logits, k=effective_k, dim=-1)
        top_probs = torch.softmax(top_logits, dim=-1)

        if cumulative_prob_threshold < 1.0 and effective_k > 1:
            cumulative_probs = torch.cumsum(top_probs, dim=-1)
            exceed_indices = (cumulative_probs >= cumulative_prob_threshold).nonzero(
                as_tuple=False
            )
            if exceed_indices.numel() > 0:
                cutoff = int(exceed_indices[0].item()) + 1
                top_probs = top_probs[:cutoff]
                top_indices = top_indices[:cutoff]

        normalized_probs = top_probs / top_probs.sum()
        return normalized_probs, top_indices
