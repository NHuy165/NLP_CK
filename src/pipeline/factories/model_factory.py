from src.outbound_adapters.data_ops.torch_data_ops import TorchDataOps
from src.outbound_adapters.models.deepseek_r1_distill_qwen_1_5b_model import (
    DeepSeekR1DistillQwen1_5BModel,
)
from src.outbound_adapters.models.deepseek_r1_distill_qwen_7b_model import (
    DeepSeekR1DistillQwen7BModel,
)
from src.outbound_adapters.models.huggingface_causal_lm_base import (
    HuggingFaceCausalLMBase,
)
from src.pipeline.config.modules.enums import ModelName, QuantizationMode
from src.pipeline.config.modules.model_config import ModelConfig
from src.pipeline.factories.utils.dtype_resolver import resolve_torch_dtype


def build_model(
    config: ModelConfig,
    cache_dir: str | None,
) -> HuggingFaceCausalLMBase:
    torch_dtype = resolve_torch_dtype(config.model_dtype)
    load_in_8bit = config.quantization == QuantizationMode.INT8
    load_in_4bit = config.quantization == QuantizationMode.INT4

    if config.model_name == ModelName.DEEPSEEK_R1_DISTILL_QWEN_1_5B:
        return DeepSeekR1DistillQwen1_5BModel(
            torch_dtype=torch_dtype,
            device_map=config.device_map,
            load_in_8bit=load_in_8bit,
            load_in_4bit=load_in_4bit,
            cache_dir=cache_dir,
        )

    if config.model_name == ModelName.DEEPSEEK_R1_DISTILL_QWEN_7B:
        return DeepSeekR1DistillQwen7BModel(
            torch_dtype=torch_dtype,
            device_map=config.device_map,
            load_in_8bit=load_in_8bit,
            load_in_4bit=load_in_4bit,
            cache_dir=cache_dir,
        )

    raise ValueError(f"Unsupported model: {config.model_name}")


def build_data_ops(
    model: HuggingFaceCausalLMBase,
    config: ModelConfig,
) -> TorchDataOps:
    return TorchDataOps(
        device=model.input_device,
        prob_dtype=resolve_torch_dtype(config.prob_dtype),
    )
