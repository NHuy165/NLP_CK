from src.data_payload.torch_data_payload import TorchDataPayload
from src.domain.data_structures.step_state import StepState
from src.domain.data_structures.thinking_mode import ThinkingMode
from src.domain.interfaces.data_payload import DataPayload
from src.domain.ports.outbound.data_ops import DataOpsOutboundPort
from src.domain.ports.outbound.latent_stepper import LatentStepperOutboundPort
from src.domain.ports.outbound.model import ModelOutboundPort


class SignalMixingStepper(LatentStepperOutboundPort):
    def __init__(
        self,
        base_stepper: LatentStepperOutboundPort,
        model: ModelOutboundPort,
        data_ops: DataOpsOutboundPort,
        think_start_token_id: int,
        think_end_token_id: int,
        initial_latent_mix_ratio: float,
        initial_explicit_mix_ratio: float,
    ) -> None:
        assert 0.0 <= initial_latent_mix_ratio <= 1.0
        assert 0.0 <= initial_explicit_mix_ratio <= 1.0

        self.base_stepper = base_stepper
        self.model = model
        self.data_ops = data_ops
        self.initial_latent_mix_ratio = initial_latent_mix_ratio
        self.initial_explicit_mix_ratio = initial_explicit_mix_ratio

        think_start_payload = self.data_ops.tokens_to_payload([think_start_token_id])
        think_end_payload = self.data_ops.tokens_to_payload([think_end_token_id])
        self.think_start_embed = self.model.embed_tokens(think_start_payload)
        self.think_end_embed = self.model.embed_tokens(think_end_payload)

    def reset(self) -> None:
        self.base_stepper.reset()

    def compute_next_embed(self, state: StepState) -> DataPayload:
        base_embed = self.base_stepper.compute_next_embed(state)

        is_entering_latent = state.current_mode == ThinkingMode.LATENT and (
            state.step == 1 or state.is_mode_switched
        )
        if is_entering_latent:
            mix_ratio = self._compute_scheduled_ratio(
                initial_ratio=self.initial_latent_mix_ratio,
                step=state.step,
                max_steps=state.max_steps,
            )
            return self._blend_embeddings(
                primary_embed=base_embed,
                signal_embed=self.think_start_embed,
                primary_weight=mix_ratio,
            )

        is_entering_explicit = (
            state.current_mode == ThinkingMode.EXPLICIT and state.is_mode_switched
        )
        if is_entering_explicit:
            mix_ratio = self._compute_scheduled_ratio(
                initial_ratio=self.initial_explicit_mix_ratio,
                step=state.step,
                max_steps=state.max_steps,
            )
            return self._blend_embeddings(
                primary_embed=base_embed,
                signal_embed=self.think_end_embed,
                primary_weight=mix_ratio,
            )

        return base_embed

    def _compute_scheduled_ratio(
        self, initial_ratio: float, step: int, max_steps: int
    ) -> float:
        return initial_ratio + (1.0 - initial_ratio) * (step / max_steps)

    def _blend_embeddings(
        self,
        primary_embed: DataPayload,
        signal_embed: DataPayload,
        primary_weight: float,
    ) -> DataPayload:
        assert isinstance(primary_embed, TorchDataPayload)
        assert isinstance(signal_embed, TorchDataPayload)

        primary_tensor = primary_embed.as_tensor()
        signal_tensor = signal_embed.as_tensor().to(
            device=primary_tensor.device,
            dtype=primary_tensor.dtype,
        )
        assert primary_tensor.shape == signal_tensor.shape

        blended = (
            primary_weight * primary_tensor + (1.0 - primary_weight) * signal_tensor
        )
        return TorchDataPayload(data=blended)
