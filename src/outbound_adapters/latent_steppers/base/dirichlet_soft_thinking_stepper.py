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
        sampling_top_k: int = 30,
        min_p: float = 0.001,
        official_source: bool = False,
        raw_full_vocab: bool = False,
        min_p_is_relative: bool = True,
    ) -> None:
        if concentration_scale <= 0.0:
            raise ValueError("concentration_scale must be positive.")
        super().__init__(
            model=model,
            data_ops=data_ops,
            temperature=temperature,
            max_candidate_tokens=max_candidate_tokens,
            cumulative_prob_threshold=cumulative_prob_threshold,
            sampling_top_k=sampling_top_k,
            min_p=min_p,
            official_source=official_source,
            raw_full_vocab=raw_full_vocab,
            min_p_is_relative=min_p_is_relative,
        )
        self.concentration_scale = concentration_scale

    def _official_dirichlet_concentration_scale(self) -> float | None:
        # Official order applies Dirichlet before concept max_topk.
        return self.concentration_scale

    def _transform_weights(self, weights: DataPayload) -> DataPayload:
        if self.official_source and not self.raw_full_vocab:
            # The official filtered extraction path already applied Dirichlet
            # before concept max_topk. Raw full-vocabulary mode bypasses that path.
            return weights
        return self.data_ops.sample_dirichlet_weights(
            weights=weights,
            concentration_scale=self.concentration_scale,
        )
