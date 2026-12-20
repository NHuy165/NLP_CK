import torch

from src.outbound_adapters.models.deepseek_r1_distill_qwen_model import (
    DeepSeekR1DistillQwenModel,
)
from src.outbound_adapters.models.huggingface_causal_lm_base import MaxMemory
from src.outbound_adapters.models.revisions import MODEL_REVISIONS


class DeepSeekR1DistillQwen1_5BModel(DeepSeekR1DistillQwenModel):
    MODEL_ID = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    MODEL_REVISION = MODEL_REVISIONS[MODEL_ID]

    def __init__(
        self,
        torch_dtype: torch.dtype,
        device_map: str,
        load_in_8bit: bool,
        load_in_4bit: bool,
        cache_dir: str | None,
        model_revision: str | None = None,
        max_memory: MaxMemory | None = None,
    ) -> None:
        super().__init__(
            model_name_or_path=self.MODEL_ID,
            torch_dtype=torch_dtype,
            device_map=device_map,
            load_in_8bit=load_in_8bit,
            load_in_4bit=load_in_4bit,
            cache_dir=cache_dir,
            model_revision=model_revision or self.MODEL_REVISION,
            max_memory=max_memory,
        )
