import math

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
        min_p: float = 0.0,
    ) -> int:
        logits_1d = self._logits_1d(logits)
        if temperature < 0.0:
            raise ValueError("temperature must be non-negative.")
        if max_candidate_tokens < 1:
            raise ValueError("max_candidate_tokens must be at least 1.")
        if not 0.0 <= min_p <= 1.0:
            raise ValueError("min_p must be in [0, 1].")
        self._validate_top_p(cumulative_prob_threshold)

        if temperature == 0.0 or max_candidate_tokens == 1:
            return int(torch.argmax(logits_1d).item())

        probs, token_ids = self._select_truncated_distribution(
            logits_1d=logits_1d.to(dtype=self.prob_dtype),
            temperature=temperature,
            max_candidate_tokens=max_candidate_tokens,
            cumulative_prob_threshold=cumulative_prob_threshold,
            min_p=min_p,
        )
        sampled_idx = int(torch.multinomial(probs, num_samples=1).item())
        return int(token_ids[sampled_idx].item())

    def compute_entropy(
        self,
        logits: DataPayload,
        temperature: float,
    ) -> float:
        logits_1d = self._logits_1d(logits)
        if temperature <= 0.0:
            raise ValueError("temperature must be positive.")

        scaled_logits = logits_1d.to(dtype=self.prob_dtype) / temperature
        log_probs = torch.log_softmax(scaled_logits, dim=-1)
        probs = torch.exp(log_probs)
        terms = torch.where(probs > 0, probs * log_probs, torch.zeros_like(probs))
        return float((-terms.sum()).item())

    def compute_categorical_kl(
        self,
        input_logits: DataPayload,
        output_logits: DataPayload,
        temperature: float,
    ) -> float:
        input_tensor = self._logits_1d(input_logits)
        output_tensor = self._logits_1d(output_logits)
        if input_tensor.shape != output_tensor.shape:
            raise ValueError("KL input and output logits must have the same shape.")
        if temperature <= 0.0:
            raise ValueError("KL temperature must be positive.")
        input_scaled = input_tensor.to(
            device=input_tensor.device,
            dtype=self.prob_dtype,
        ) / temperature
        output_scaled = (
            output_tensor.to(
                device=input_tensor.device,
                dtype=self.prob_dtype,
            )
            / temperature
        )
        log_p = torch.log_softmax(input_scaled, dim=-1)
        log_q = torch.log_softmax(output_scaled, dim=-1)
        p = torch.exp(log_p)
        terms = torch.where(
            p > 0,
            p * (log_p - log_q),
            torch.zeros_like(p),
        )
        divergence = float(terms.sum().item())
        if not math.isfinite(divergence):
            raise ValueError("Embedding KL divergence is not finite.")
        return max(0.0, divergence)

    def tokens_to_payload(self, token_ids: list[int]) -> DataPayload:
        if not token_ids:
            raise ValueError("token_ids must not be empty.")
        tensor = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        return TorchDataPayload(data=tensor)

    def extract_raw_softmax_candidates(
        self,
        logits: DataPayload,
        temperature: float = 1.0,
    ) -> tuple[DataPayload, DataPayload]:
        """Return the unfiltered full-vocabulary distribution used by SwiR."""
        logits_1d = self._logits_1d(logits)
        if temperature <= 0.0:
            raise ValueError("temperature must be positive.")
        probs = torch.softmax(
            logits_1d.to(dtype=self.prob_dtype) / temperature,
            dim=-1,
        )
        token_ids = torch.arange(
            logits_1d.shape[0],
            dtype=torch.long,
            device=logits_1d.device,
        )
        return TorchDataPayload(data=probs), TorchDataPayload(data=token_ids)

    def extract_concept_candidates(
        self,
        logits: DataPayload,
        temperature: float,
        max_candidate_tokens: int,
        cumulative_prob_threshold: float,
        sampling_top_k: int | None = None,
        min_p: float = 0.0,
        min_p_is_relative: bool = True,
        dirichlet_concentration_scale: float | None = None,
    ) -> tuple[DataPayload, DataPayload]:
        """Extract concept weights and IDs.

        With ``sampling_top_k=None`` this retains the original PAPER-compatible
        top-k/top-p implementation. Supplying it selects the official pipeline:
        full-vocabulary softmax/T, sampling top-k, top-p, optional min-p,
        optional full-distribution Dirichlet noise, then concept ``max_topk``.
        """
        logits_1d = self._logits_1d(logits)
        if temperature <= 0.0:
            raise ValueError("temperature must be positive.")
        if max_candidate_tokens < 1:
            raise ValueError("max_candidate_tokens must be at least 1.")
        self._validate_top_p(cumulative_prob_threshold)
        if not 0.0 <= min_p <= 1.0:
            raise ValueError("min_p must be in [0, 1].")

        if sampling_top_k is None:
            probs, token_ids = self._select_truncated_distribution(
                logits_1d=logits_1d.to(dtype=self.prob_dtype),
                temperature=temperature,
                max_candidate_tokens=max_candidate_tokens,
                cumulative_prob_threshold=cumulative_prob_threshold,
            )
            return TorchDataPayload(data=probs), TorchDataPayload(data=token_ids)

        if sampling_top_k < 1:
            raise ValueError("sampling_top_k must be at least 1.")
        probs = torch.softmax(
            logits_1d.to(dtype=self.prob_dtype) / temperature,
            dim=-1,
        )
        probs = self._apply_official_sampling_filters(
            probs=probs,
            sampling_top_k=sampling_top_k,
            cumulative_prob_threshold=cumulative_prob_threshold,
            min_p=min_p,
            min_p_is_relative=min_p_is_relative,
        )

        if dirichlet_concentration_scale is not None:
            sampled = self.sample_dirichlet_weights(
                weights=TorchDataPayload(data=probs),
                concentration_scale=dirichlet_concentration_scale,
            )
            probs = self._tensor(sampled, "weights")

        effective_k = min(max_candidate_tokens, probs.shape[0])
        top_probs, top_indices = torch.topk(probs, k=effective_k, dim=-1)
        top_probs = self._normalize(top_probs)
        return TorchDataPayload(data=top_probs), TorchDataPayload(data=top_indices)

    def sort_candidates_by_weight(
        self,
        weights: DataPayload,
        token_ids: DataPayload,
    ) -> tuple[DataPayload, DataPayload]:
        weight_tensor = self._tensor(weights, "weights")
        id_tensor = self._tensor(token_ids, "token_ids")
        if weight_tensor.ndim != 1 or id_tensor.ndim != 1:
            raise ValueError("Candidate weights and token IDs must be one-dimensional.")
        if weight_tensor.shape != id_tensor.shape:
            raise ValueError("Candidate weights and token IDs must have equal length.")
        sorted_weights, order = torch.sort(weight_tensor, descending=True)
        return (
            TorchDataPayload(data=sorted_weights),
            TorchDataPayload(data=id_tensor.index_select(0, order)),
        )

    def get_dominant_token_id(
        self,
        weights: DataPayload,
        token_ids: DataPayload,
    ) -> int:
        weight_tensor = self._tensor(weights, "weights")
        id_tensor = self._tensor(token_ids, "token_ids")
        if weight_tensor.ndim != 1 or id_tensor.ndim != 1:
            raise ValueError("Candidate weights and token IDs must be one-dimensional.")
        if weight_tensor.shape != id_tensor.shape or weight_tensor.numel() == 0:
            raise ValueError("Candidates must be non-empty and have equal length.")
        dominant_idx = int(torch.argmax(weight_tensor).item())
        return int(id_tensor[dominant_idx].item())

    def compute_weighted_embedding(
        self,
        weights: DataPayload,
        embeds: DataPayload,
    ) -> DataPayload:
        weight_tensor = self._tensor(weights, "weights")
        embed_tensor = self._tensor(embeds, "embeds")
        if weight_tensor.ndim != 1 or embed_tensor.ndim != 2:
            raise ValueError("weights must be 1-D and embeds must be 2-D.")
        if weight_tensor.shape[0] != embed_tensor.shape[0]:
            raise ValueError("Each candidate embedding must have one weight.")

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
        primary_tensor = self._tensor(primary_embed, "primary_embed")
        signal_tensor = self._tensor(signal_embed, "signal_embed").to(
            device=primary_tensor.device,
            dtype=primary_tensor.dtype,
        )
        if not 0.0 <= primary_weight <= 1.0:
            raise ValueError("primary_weight must be in [0, 1].")
        if primary_tensor.shape != signal_tensor.shape:
            raise ValueError("Blended embeddings must have identical shapes.")

        blended = primary_weight * primary_tensor.to(dtype=self.prob_dtype) + (
            1.0 - primary_weight
        ) * signal_tensor.to(dtype=self.prob_dtype)
        return TorchDataPayload(data=blended.to(dtype=primary_tensor.dtype))

    def sample_gumbel_softmax_weights(
        self,
        weights: DataPayload,
        gumbel_temperature: float,
    ) -> DataPayload:
        probs = self._tensor(weights, "weights").to(dtype=self.prob_dtype)
        if gumbel_temperature <= 0.0:
            raise ValueError("gumbel_temperature must be positive.")
        if probs.ndim != 1:
            raise ValueError("weights must be one-dimensional.")

        if probs.shape[0] == 1:
            return TorchDataPayload(data=torch.ones_like(probs))

        eps = torch.finfo(self.prob_dtype).eps
        tiny = torch.finfo(self.prob_dtype).tiny
        uniform = torch.rand_like(probs).clamp(min=eps, max=1.0 - eps)
        gumbel_noise = -torch.log(-torch.log(uniform))
        log_probs = torch.where(
            probs > 0,
            torch.log(probs.clamp_min(tiny)),
            torch.full_like(probs, float("-inf")),
        )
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
        probs = self._tensor(weights, "weights").to(dtype=self.prob_dtype)
        if concentration_scale <= 0.0:
            raise ValueError("concentration_scale must be positive.")
        if probs.ndim != 1:
            raise ValueError("weights must be one-dimensional.")

        if probs.shape[0] == 1:
            return TorchDataPayload(data=torch.ones_like(probs))

        eps = torch.finfo(self.prob_dtype).eps
        support_mask = probs > 0
        concentration = (probs * concentration_scale).clamp(min=eps)
        sampled = Dirichlet(concentration).sample()
        # Clamping is needed by Dirichlet, but filtered-out tokens must stay out.
        sampled = sampled * support_mask.to(dtype=sampled.dtype)
        return TorchDataPayload(data=self._normalize(sampled))

    def compute_normalized_candidate_entropy(
        self,
        logits: DataPayload,
        max_candidate_tokens: int,
        temperature: float,
        sampling_top_k: int | None = None,
        cumulative_prob_threshold: float = 1.0,
        min_p: float = 0.0,
        min_p_is_relative: bool = True,
    ) -> float:
        logits_1d = self._logits_1d(logits)
        if max_candidate_tokens < 2:
            raise ValueError("Normalized candidate entropy requires at least two candidates.")
        if temperature <= 0.0:
            raise ValueError("temperature must be positive.")
        self._validate_top_p(cumulative_prob_threshold)
        if not 0.0 <= min_p <= 1.0:
            raise ValueError("min_p must be in [0, 1].")

        probs = torch.softmax(
            logits_1d.to(dtype=self.prob_dtype) / temperature,
            dim=-1,
        )
        if sampling_top_k is not None:
            if sampling_top_k < 1:
                raise ValueError("sampling_top_k must be at least 1.")
            probs = self._apply_official_sampling_filters(
                probs=probs,
                sampling_top_k=sampling_top_k,
                cumulative_prob_threshold=cumulative_prob_threshold,
                min_p=min_p,
                min_p_is_relative=min_p_is_relative,
            )
        return self._normalized_candidate_entropy_from_probs(
            probs=probs,
            max_candidate_tokens=max_candidate_tokens,
        )

    def apply_contrastive_regularization(
        self,
        soft_embedding: DataPayload,
        dominant_embedding: DataPayload,
        normalized_entropy: float,
    ) -> DataPayload:
        soft_tensor = self._tensor(soft_embedding, "soft_embedding")
        dominant_tensor = self._tensor(dominant_embedding, "dominant_embedding").to(
            device=soft_tensor.device,
            dtype=soft_tensor.dtype,
        )
        if not 0.0 <= normalized_entropy <= 1.0:
            raise ValueError("normalized_entropy must be in [0, 1].")
        if soft_tensor.ndim != 3 or soft_tensor.shape[0] != 1:
            raise ValueError("soft_embedding must have shape [1, sequence, hidden].")
        if soft_tensor.shape != dominant_tensor.shape:
            raise ValueError("Contrastive embeddings must have identical shapes.")

        soft_fp = soft_tensor.to(dtype=self.prob_dtype)
        dominant_fp = dominant_tensor.to(dtype=self.prob_dtype)
        difference = soft_fp - dominant_fp
        difference_norm = torch.linalg.vector_norm(difference, dim=-1, keepdim=True)
        eps = torch.finfo(difference_norm.dtype).eps
        # Eq. (8)-(9): H * (delta / (||delta|| + eps)) * ||delta||.
        regularized_embedding = soft_fp + normalized_entropy * (
            difference / (difference_norm + eps)
        ) * difference_norm
        return TorchDataPayload(data=regularized_embedding.to(dtype=soft_tensor.dtype))

    def _select_truncated_distribution(
        self,
        logits_1d: torch.Tensor,
        temperature: float,
        max_candidate_tokens: int,
        cumulative_prob_threshold: float,
        min_p: float = 0.0,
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

        if min_p > 0.0:
            threshold = float(top_probs.max().item()) * min_p
            keep = top_probs >= threshold
            top_probs = top_probs[keep]
            top_indices = top_indices[keep]

        return self._normalize(top_probs), top_indices

    def _apply_official_sampling_filters(
        self,
        probs: torch.Tensor,
        sampling_top_k: int,
        cumulative_prob_threshold: float,
        min_p: float,
        min_p_is_relative: bool,
    ) -> torch.Tensor:
        filtered = torch.zeros_like(probs)
        effective_k = min(sampling_top_k, probs.shape[0])
        top_probs, top_indices = torch.topk(probs, k=effective_k, dim=-1)
        filtered.scatter_(-1, top_indices, top_probs)
        filtered = self._normalize(filtered)

        if cumulative_prob_threshold < 1.0:
            sorted_probs, sorted_indices = torch.sort(filtered, descending=True)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
            keep_sorted = (
                cumulative_probs - sorted_probs
            ) < cumulative_prob_threshold
            keep_sorted[0] = True
            sorted_probs = sorted_probs * keep_sorted.to(dtype=sorted_probs.dtype)
            filtered = torch.zeros_like(filtered).scatter(
                -1, sorted_indices, sorted_probs
            )
            filtered = self._normalize(filtered)

        if min_p > 0.0:
            threshold = min_p
            if min_p_is_relative:
                threshold = float(filtered.max().item()) * min_p
            filtered = torch.where(
                filtered < threshold,
                torch.zeros_like(filtered),
                filtered,
            )
            filtered = self._normalize(filtered)
        return filtered

    def _normalized_candidate_entropy_from_probs(
        self,
        probs: torch.Tensor,
        max_candidate_tokens: int,
    ) -> float:
        effective_candidates = min(max_candidate_tokens, probs.shape[0])
        top_probs, _ = torch.topk(probs, k=effective_candidates, dim=-1)
        top_probs = self._normalize(top_probs)
        log_probs = torch.log(top_probs.clamp(min=torch.finfo(top_probs.dtype).tiny))
        entropy = -(top_probs * log_probs).sum()
        if effective_candidates == 1:
            return 0.0
        max_entropy = torch.log(
            torch.tensor(
                float(effective_candidates),
                dtype=self.prob_dtype,
                device=probs.device,
            )
        )
        normalized_entropy = torch.clamp(entropy / max_entropy, min=0.0, max=1.0)
        return float(normalized_entropy.item())

    def _logits_1d(self, logits: DataPayload) -> torch.Tensor:
        tensor = self._tensor(logits, "logits")
        if tensor.ndim != 1:
            raise ValueError("logits must be one-dimensional.")
        return tensor

    def _tensor(self, payload: DataPayload, name: str) -> torch.Tensor:
        if not isinstance(payload, TorchDataPayload):
            raise ValueError(f"{name} must be a TorchDataPayload.")
        return payload.as_tensor()

    def _normalize(self, probs: torch.Tensor) -> torch.Tensor:
        total = probs.sum()
        if float(total.item()) <= 0.0:
            raise ValueError("Sampling filters removed every candidate token.")
        return probs / total

    @staticmethod
    def _validate_top_p(top_p: float) -> None:
        if not 0.0 < top_p <= 1.0:
            raise ValueError("cumulative_prob_threshold must be in (0, 1].")
