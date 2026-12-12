import torch

_TORCH_DTYPE_MAP: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def resolve_torch_dtype(dtype_name: str) -> torch.dtype:
    assert dtype_name in _TORCH_DTYPE_MAP, f"Unsupported dtype: {dtype_name}"
    return _TORCH_DTYPE_MAP[dtype_name]
