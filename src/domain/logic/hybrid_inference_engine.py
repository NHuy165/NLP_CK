from abc import abstractmethod

from src.domain.data_structures.generation_input import GenerationInput
from src.domain.data_structures.generation_output import GenerationOutput
from src.domain.ports.inbound.inference_engine import InferenceEngineInboundPort
from src.domain.ports.outbound.data_ops import DataOpsOutboundPort
from src.domain.ports.outbound.latent_stepper import LatentStepperOutboundPort
from src.domain.ports.outbound.model import ModelOutboundPort
from src.domain.ports.outbound.switching_policy import SwitchingPolicyOutboundPort


class HybridInferenceEngine(InferenceEngineInboundPort):
    """Domain Logic cốt lõi: điều phối vòng lặp inference qua các Outbound Ports."""

    def __init__(
        self,
        model_port: ModelOutboundPort,
        tensor_ops: DataOpsOutboundPort,
        policy: SwitchingPolicyOutboundPort,
        latent_stepper: LatentStepperOutboundPort | None = None,
    ) -> None:
        self.model = model_port
        self.ops = tensor_ops
        self.policy = policy
        self.latent_stepper = latent_stepper

    @abstractmethod
    def generate(self, generation_input: GenerationInput) -> GenerationOutput:
        pass
