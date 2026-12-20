from src.domain.data_structures.step_state import StepState
from src.domain.interfaces.data_payload import DataPayload
from src.domain.ports.outbound.data_ops import DataOpsOutboundPort
from src.domain.ports.outbound.latent_stepper import LatentStepperOutboundPort
from src.domain.ports.outbound.model import ModelOutboundPort


class SoftThinkingStepper(LatentStepperOutboundPort):
    def __init__(
        self,
        model: ModelOutboundPort,
        data_ops: DataOpsOutboundPort,
        temperature: float,
        max_candidate_tokens: int,
        cumulative_prob_threshold: float,
        sampling_top_k: int = 30,
        min_p: float = 0.001,
        official_source: bool = False,
        raw_full_vocab: bool = False,
        min_p_is_relative: bool = True,
    ) -> None:
        if temperature <= 0.0:
            raise ValueError("Stepper temperature must be positive.")
        if max_candidate_tokens < 1:
            raise ValueError("max_candidate_tokens must be at least 1.")
        if not 0.0 < cumulative_prob_threshold <= 1.0:
            raise ValueError("cumulative_prob_threshold must be in (0, 1].")
        if sampling_top_k < 1:
            raise ValueError("sampling_top_k must be at least 1.")
        if not 0.0 <= min_p <= 1.0:
            raise ValueError("min_p must be in [0, 1].")

        self.model = model
        self.data_ops = data_ops
        self.temperature = temperature
        self.max_candidate_tokens = max_candidate_tokens
        self.cumulative_prob_threshold = cumulative_prob_threshold
        self.sampling_top_k = sampling_top_k
        self.min_p = min_p
        self.official_source = official_source
        self.raw_full_vocab = raw_full_vocab
        self.min_p_is_relative = min_p_is_relative
        self.last_representative_token_id: int | None = None
        self.representative_token_ids: list[int] = []

    def reset(self) -> None:
        self.last_representative_token_id = None
        self.representative_token_ids = []

    def compute_next_embed(self, state: StepState) -> DataPayload:
        # SwiReasoning also invokes the stepper on its first EXPLICIT switch step.
        if state.current_mode is None:
            raise ValueError("A thinking mode is required before latent stepping.")

        if self.raw_full_vocab:
            candidate_weights, candidate_token_ids = self._extract_raw_full_vocab(
                state
            )
            final_weights = self._transform_weights(candidate_weights)
        else:
            candidate_weights, candidate_token_ids = (
                self._extract_concept_candidates(state)
            )
            final_weights = self._transform_weights(candidate_weights)
            if self.official_source:
                candidate_weights, candidate_token_ids = self._sort_candidates(
                    final_weights, candidate_token_ids
                )
                final_weights = candidate_weights

        representative_token_id = self._get_dominant_token_id(
            weights=final_weights,
            token_ids=candidate_token_ids,
            fallback_token_id=state.most_probable_token_id,
        )
        self.last_representative_token_id = representative_token_id
        self.representative_token_ids.append(representative_token_id)
        state.latent_representative_token_id = representative_token_id

        candidate_embeds = self.model.embed_tokens(candidate_token_ids)
        return self.data_ops.compute_weighted_embedding(
            weights=final_weights,
            embeds=candidate_embeds,
        )

    def _extract_raw_full_vocab(
        self, state: StepState
    ) -> tuple[DataPayload, DataPayload]:
        extractor = getattr(self.data_ops, "extract_raw_softmax_candidates", None)
        if extractor is None:
            raise ValueError(
                "Raw full-vocabulary Swi reasoning requires TorchDataOps support."
            )
        return extractor(logits=state.logits, temperature=1.0)

    def _extract_concept_candidates(
        self, state: StepState
    ) -> tuple[DataPayload, DataPayload]:
        kwargs: dict[str, object] = {}
        if self.official_source:
            kwargs = {
                "sampling_top_k": self.sampling_top_k,
                "min_p": self.min_p,
                "min_p_is_relative": self.min_p_is_relative,
                "dirichlet_concentration_scale": (
                    self._official_dirichlet_concentration_scale()
                ),
            }
        return self.data_ops.extract_concept_candidates(
            logits=state.logits,
            temperature=self.temperature,
            max_candidate_tokens=self.max_candidate_tokens,
            cumulative_prob_threshold=self.cumulative_prob_threshold,
            **kwargs,  # type: ignore[arg-type]
        )

    def _sort_candidates(
        self,
        weights: DataPayload,
        token_ids: DataPayload,
    ) -> tuple[DataPayload, DataPayload]:
        sorter = getattr(self.data_ops, "sort_candidates_by_weight", None)
        if sorter is None:
            raise ValueError("Official candidate extraction requires candidate sorting.")
        return sorter(weights=weights, token_ids=token_ids)

    def _get_dominant_token_id(
        self,
        weights: DataPayload,
        token_ids: DataPayload,
        fallback_token_id: int,
    ) -> int:
        getter = getattr(self.data_ops, "get_dominant_token_id", None)
        if getter is not None:
            return int(getter(weights=weights, token_ids=token_ids))
        if type(self) is SoftThinkingStepper:
            return fallback_token_id
        raise ValueError(
            "Stochastic steppers require dominant-token inspection after noise."
        )

    def _official_dirichlet_concentration_scale(self) -> float | None:
        return None

    def _transform_weights(self, weights: DataPayload) -> DataPayload:
        """Vanilla Soft Thinking is the identity transform."""
        return weights
