import torch

from src.data_payload.torch_data_payload import TorchDataPayload
from src.domain.interfaces.data_payload import DataPayload
from src.outbound_adapters.models.huggingface_causal_lm_base import (
    HuggingFaceCausalLMBase,
    MaxMemory,
)


class DeepSeekR1DistillQwenModel(HuggingFaceCausalLMBase):
    def __init__(
        self,
        model_name_or_path: str,
        torch_dtype: torch.dtype,
        device_map: str,
        load_in_8bit: bool,
        load_in_4bit: bool,
        cache_dir: str | None,
        model_revision: str | None = None,
        max_memory: MaxMemory | None = None,
    ) -> None:
        super().__init__(
            model_name_or_path=model_name_or_path,
            torch_dtype=torch_dtype,
            device_map=device_map,
            load_in_8bit=load_in_8bit,
            load_in_4bit=load_in_4bit,
            cache_dir=cache_dir,
            model_revision=model_revision,
            max_memory=max_memory,
        )
        assert getattr(self.tokenizer, "chat_template", None) is not None

    def encode(self, text: str) -> DataPayload:
        messages = [{"role": "user", "content": text}]
        formatted_prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        assert isinstance(formatted_prompt, str)

        token_ids = self.tokenizer.encode(
            formatted_prompt,
            add_special_tokens=False,
            return_tensors="pt",
        )
        assert token_ids.ndim == 2
        assert token_ids.shape[0] == 1

        return TorchDataPayload(data=token_ids.to(device=self.input_device))
