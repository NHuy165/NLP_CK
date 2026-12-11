from src.domain.interfaces.data_payload import DataPayload
from src.domain.ports.outbound.data_ops import DataOpsOutboundPort
from src.domain.ports.outbound.model import ModelOutboundPort
from src.outbound_adapters.latent_steppers.base.soft_thinking_stepper import (
    SoftThinkingStepper,
)


class GumbelSoftThinkingStepper(SoftThinkingStepper):
    def __init__(
        self,
        model: ModelOutboundPort,
        data_ops: DataOpsOutboundPort,
        temperature: float,
        max_candidate_tokens: int,
        cumulative_prob_threshold: float,
        gumbel_temperature: float,
    ) -> None:
        assert gumbel_temperature > 0.0
        super().__init__(
            model=model,
            data_ops=data_ops,
            temperature=temperature,
            max_candidate_tokens=max_candidate_tokens,
            cumulative_prob_threshold=cumulative_prob_threshold,
        )
        self.gumbel_temperature = gumbel_temperature

    def _transform_weights(self, weights: DataPayload) -> DataPayload:
        return self.data_ops.sample_gumbel_softmax_weights(
            weights=weights,
            gumbel_temperature=self.gumbel_temperature,
        )
