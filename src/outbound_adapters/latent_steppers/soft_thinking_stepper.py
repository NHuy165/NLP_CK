from src.domain.data_structures.step_state import StepState
from src.domain.data_structures.thinking_mode import ThinkingMode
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
    ) -> None:
        assert temperature > 0.0
        assert max_candidate_tokens >= 1
        assert 0.0 < cumulative_prob_threshold <= 1.0

        self.model = model
        self.data_ops = data_ops
        self.temperature = temperature
        self.max_candidate_tokens = max_candidate_tokens
        self.cumulative_prob_threshold = cumulative_prob_threshold

    def compute_next_embed(self, state: StepState) -> DataPayload:
        assert state.current_mode == ThinkingMode.LATENT

        candidate_weights, candidate_token_ids = (
            self.data_ops.extract_concept_candidates(
                logits=state.logits,
                temperature=self.temperature,
                max_candidate_tokens=self.max_candidate_tokens,
                cumulative_prob_threshold=self.cumulative_prob_threshold,
            )
        )
        final_weights = self._transform_weights(candidate_weights)
        candidate_embeds = self.model.embed_tokens(candidate_token_ids)
        return self.data_ops.compute_weighted_embedding(
            weights=final_weights,
            embeds=candidate_embeds,
        )

    def _transform_weights(self, weights: DataPayload) -> DataPayload:
        return weights
