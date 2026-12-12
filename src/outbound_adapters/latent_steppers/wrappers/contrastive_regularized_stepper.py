from src.domain.data_structures.step_state import StepState
from src.domain.interfaces.data_payload import DataPayload
from src.domain.ports.outbound.data_ops import DataOpsOutboundPort
from src.domain.ports.outbound.latent_stepper import LatentStepperOutboundPort
from src.domain.ports.outbound.model import ModelOutboundPort


class ContrastiveRegularizedStepper(LatentStepperOutboundPort):
    def __init__(
        self,
        base_stepper: LatentStepperOutboundPort,
        model: ModelOutboundPort,
        data_ops: DataOpsOutboundPort,
        max_candidate_tokens: int,
        temperature: float,
    ) -> None:
        assert max_candidate_tokens >= 2
        assert temperature > 0.0
        self.base_stepper = base_stepper
        self.model = model
        self.data_ops = data_ops
        self.max_candidate_tokens = max_candidate_tokens
        self.temperature = temperature

    def reset(self) -> None:
        self.base_stepper.reset()

    def compute_next_embed(self, state: StepState) -> DataPayload:
        base_embedding = self.base_stepper.compute_next_embed(state)

        dominant_token_payload = self.data_ops.tokens_to_payload(
            [state.most_probable_token_id]
        )
        dominant_embedding = self.model.embed_tokens(dominant_token_payload)

        normalized_entropy = self.data_ops.compute_normalized_candidate_entropy(
            logits=state.logits,
            max_candidate_tokens=self.max_candidate_tokens,
            temperature=self.temperature,
        )
        return self.data_ops.apply_contrastive_regularization(
            soft_embedding=base_embedding,
            dominant_embedding=dominant_embedding,
            normalized_entropy=normalized_entropy,
        )
