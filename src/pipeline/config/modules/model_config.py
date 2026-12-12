from dataclasses import dataclass

from src.pipeline.config.modules.enums import ModelName, QuantizationMode


@dataclass(frozen=True)
class ModelConfig:
    model_name: ModelName
    model_dtype: str = "float16"
    prob_dtype: str = "float32"
    device_map: str = "auto"
    quantization: QuantizationMode = QuantizationMode.NONE
    think_start_text: str = "<think>"
    think_end_text: str = "</think>"
