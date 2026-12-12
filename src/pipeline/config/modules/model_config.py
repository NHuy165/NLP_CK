from dataclasses import dataclass

from src.pipeline.config.modules.enums import ModelName, QuantizationMode

SUPPORTED_TORCH_DTYPES: frozenset[str] = frozenset({"float16", "bfloat16", "float32"})


@dataclass(frozen=True)
class ModelConfig:
    model_name: ModelName
    model_dtype: str = "float16"
    prob_dtype: str = "float32"
    device_map: str = "auto"
    quantization: QuantizationMode = QuantizationMode.NONE
    think_start_text: str = "<think>"
    think_end_text: str = "</think>"

    def __post_init__(self) -> None:
        assert self.model_dtype in SUPPORTED_TORCH_DTYPES, (
            f"Unsupported model_dtype: {self.model_dtype}"
        )
        assert self.prob_dtype in SUPPORTED_TORCH_DTYPES, (
            f"Unsupported prob_dtype: {self.prob_dtype}"
        )
