import torch

from src.pipeline.config.modules.model_config import SUPPORTED_TORCH_DTYPES

_TORCH_DTYPE_MAP: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}

assert set(_TORCH_DTYPE_MAP) == set(SUPPORTED_TORCH_DTYPES)


def resolve_torch_dtype(dtype_name: str) -> torch.dtype:
    assert dtype_name in _TORCH_DTYPE_MAP, f"Unsupported dtype: {dtype_name}"
    return _TORCH_DTYPE_MAP[dtype_name]
