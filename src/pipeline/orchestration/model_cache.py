import gc
from pathlib import Path

import torch

from src.outbound_adapters.data_ops.torch_data_ops import TorchDataOps
from src.outbound_adapters.models.huggingface_causal_lm_base import (
    HuggingFaceCausalLMBase,
)
from src.pipeline.config.modules.enums import ModelName, QuantizationMode
from src.pipeline.config.modules.model_config import ModelConfig
from src.pipeline.factories.model_factory import build_data_ops, build_model

ModelCacheKey = tuple[ModelName, str, str, QuantizationMode, str | None]


class ModelCache:
    def __init__(self, cache_dir: Path | None) -> None:
        self._cache_dir = str(cache_dir) if cache_dir is not None else None
        self._current_model_key: ModelCacheKey | None = None
        self._current_prob_dtype: str | None = None
        self._model: HuggingFaceCausalLMBase | None = None
        self._data_ops: TorchDataOps | None = None

    def get_or_load(
        self,
        config: ModelConfig,
    ) -> tuple[HuggingFaceCausalLMBase, TorchDataOps]:
        target_key = self._make_key(config)

        if self._current_model_key != target_key:
            self.clear()
            self._model = build_model(config=config, cache_dir=self._cache_dir)
            self._data_ops = build_data_ops(model=self._model, config=config)
            self._current_model_key = target_key
            self._current_prob_dtype = config.prob_dtype
        elif self._current_prob_dtype != config.prob_dtype:
            assert self._model is not None
            self._data_ops = build_data_ops(model=self._model, config=config)
            self._current_prob_dtype = config.prob_dtype

        assert self._model is not None
        assert self._data_ops is not None
        return self._model, self._data_ops

    def clear(self) -> None:
        self._model = None
        self._data_ops = None
        self._current_model_key = None
        self._current_prob_dtype = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _make_key(self, config: ModelConfig) -> ModelCacheKey:
        return (
            config.model_name,
            config.model_dtype,
            config.device_map,
            config.quantization,
            config.model_revision,
        )
