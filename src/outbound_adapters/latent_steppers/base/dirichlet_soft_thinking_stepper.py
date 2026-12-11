from src.domain.interfaces.data_payload import DataPayload
from src.domain.ports.outbound.data_ops import DataOpsOutboundPort
from src.domain.ports.outbound.model import ModelOutboundPort
from src.outbound_adapters.latent_steppers.base.soft_thinking_stepper import (
    SoftThinkingStepper,
)


class DirichletSoftThinkingStepper(SoftThinkingStepper):
    def __init__(
        self,
        model: ModelOutboundPort,
        data_ops: DataOpsOutboundPort,
        temperature: float,
        max_candidate_tokens: int,
        cumulative_prob_threshold: float,
        concentration_scale: float,
    ) -> None:
        assert concentration_scale > 0.0
        super().__init__(
            model=model,
            data_ops=data_ops,
            temperature=temperature,
            max_candidate_tokens=max_candidate_tokens,
            cumulative_prob_threshold=cumulative_prob_threshold,
        )
        self.concentration_scale = concentration_scale

    def _transform_weights(self, weights: DataPayload) -> DataPayload:
        return self.data_ops.sample_dirichlet_weights(
            weights=weights,
            concentration_scale=self.concentration_scale,
        )
