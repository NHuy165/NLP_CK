from abc import abstractmethod

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from transformers.cache_utils import Cache, DynamicCache

from src.data_payload.torch_data_payload import TorchDataPayload
from src.domain.interfaces.data_payload import DataPayload
from src.domain.ports.outbound.model import ModelOutboundPort


class HuggingFaceCausalLMBase(ModelOutboundPort):
    def __init__(
        self,
        model_name_or_path: str,
        torch_dtype: torch.dtype,
        device_map: str,
        load_in_8bit: bool,
        load_in_4bit: bool,
        cache_dir: str | None,
    ) -> None:
        assert not (load_in_8bit and load_in_4bit)

        quantization_config: BitsAndBytesConfig | None = None
        if load_in_8bit:
            quantization_config = BitsAndBytesConfig(load_in_8bit=True)
        elif load_in_4bit:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch_dtype,
            )

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            cache_dir=cache_dir,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            dtype=torch_dtype,
            device_map=device_map,
            use_kernels=False,
            quantization_config=quantization_config,
            cache_dir=cache_dir,
        )
        self.model.eval()

        self.input_embeddings = self.model.get_input_embeddings()
        assert isinstance(self.input_embeddings.weight, torch.Tensor)
        self.input_device: torch.device = self.input_embeddings.weight.device

        self.stop_token_ids = self._collect_stop_token_ids()

    @abstractmethod
    def encode(self, text: str) -> DataPayload:
        pass

    def decode(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=False)

    def embed_tokens(self, token_ids: DataPayload) -> DataPayload:
        assert isinstance(token_ids, TorchDataPayload)
        ids_tensor = token_ids.as_tensor().to(device=self.input_device)
        assert ids_tensor.ndim in (1, 2)

        with torch.no_grad():
            embeds = self.input_embeddings(ids_tensor)

        assert isinstance(embeds, torch.Tensor)
        return TorchDataPayload(data=embeds)

    def forward_tokens(
        self, token_ids: DataPayload, past_context: DataPayload | None = None
    ) -> tuple[DataPayload, DataPayload]:
        assert isinstance(token_ids, TorchDataPayload)
        ids_tensor = token_ids.as_tensor()
        assert ids_tensor.ndim == 2
        assert ids_tensor.shape[0] == 1

        embeds = self.embed_tokens(token_ids)
        return self.forward_embeds(embeds, past_context=past_context)

    def forward_embeds(
        self, token_embeds: DataPayload, past_context: DataPayload | None = None
    ) -> tuple[DataPayload, DataPayload]:
        assert isinstance(token_embeds, TorchDataPayload)
        embeds_tensor = token_embeds.as_tensor().to(device=self.input_device)
        assert embeds_tensor.ndim == 3
        assert embeds_tensor.shape[0] == 1

        if past_context is None:
            cache: Cache = DynamicCache()
        else:
            assert isinstance(past_context, TorchDataPayload)
            cache = past_context.as_cache()

        with torch.no_grad():
            outputs = self.model(
                inputs_embeds=embeds_tensor,
                past_key_values=cache,
                use_cache=True,
            )

        last_step_logits = (
            outputs.logits[0, -1, :].detach().to(device=self.input_device)
        )
        assert last_step_logits.ndim == 1

        updated_cache = outputs.past_key_values
        assert isinstance(updated_cache, Cache)

        return (
            TorchDataPayload(data=last_step_logits),
            TorchDataPayload(data=updated_cache),
        )

    def is_stop_token(self, token_id: int) -> bool:
        return token_id in self.stop_token_ids

    def encode_plain_tokens(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def _collect_stop_token_ids(self) -> set[int]:
        stop_ids: set[int] = set()
        if self.tokenizer.eos_token_id is not None:
            stop_ids.add(int(self.tokenizer.eos_token_id))

        generation_eos = getattr(self.model.generation_config, "eos_token_id", None)
        if isinstance(generation_eos, int):
            stop_ids.add(generation_eos)
        elif isinstance(generation_eos, list):
            stop_ids.update(int(tid) for tid in generation_eos)

        assert len(stop_ids) >= 1
        return stop_ids
