from dataclasses import dataclass

from src.outbound_adapters.models.revisions import resolve_model_revision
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
    model_revision: str | None = None

    def __post_init__(self) -> None:
        if self.model_dtype not in SUPPORTED_TORCH_DTYPES:
            raise ValueError(f"Unsupported model_dtype: {self.model_dtype}")
        if self.prob_dtype not in SUPPORTED_TORCH_DTYPES:
            raise ValueError(f"Unsupported prob_dtype: {self.prob_dtype}")
        if not isinstance(self.quantization, QuantizationMode):
            raise ValueError(f"Unsupported quantization mode: {self.quantization!r}")

        # Resolve the default eagerly so config.json records the exact immutable
        # checkpoint/tokenizer revision used by this run, not a moving branch.
        object.__setattr__(
            self,
            "model_revision",
            resolve_model_revision(self.model_name, self.model_revision),
        )
