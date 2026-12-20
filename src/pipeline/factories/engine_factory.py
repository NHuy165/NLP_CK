from src.domain.logic.inference_engine import InferenceEngine
from src.domain.ports.outbound.data_ops import DataOpsOutboundPort
from src.outbound_adapters.models.huggingface_causal_lm_base import (
    HuggingFaceCausalLMBase,
)
from src.pipeline.config.pipeline_config import PipelineConfig
from src.pipeline.factories.policy_factory import build_switching_policy
from src.pipeline.factories.stepper_factory import build_latent_stepper
from src.pipeline.factories.utils.seed_setter import set_random_seed


def build_inference_engine(
    model: HuggingFaceCausalLMBase,
    data_ops: DataOpsOutboundPort,
    config: PipelineConfig,
) -> InferenceEngine:
    set_random_seed(
        config.generation.seed, deterministic=config.generation.deterministic
    )
    policy = build_switching_policy(model, data_ops, config)
    latent_stepper = build_latent_stepper(model, data_ops, config)
    return InferenceEngine(
        model=model,
        data_ops=data_ops,
        policy=policy,
        latent_stepper=latent_stepper,
        think_end_text=config.model.think_end_text,
    )
