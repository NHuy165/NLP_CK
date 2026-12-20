import hashlib
import os
import random

import torch


def set_random_seed(seed: int, deterministic: bool = True) -> None:
    if seed < 0:
        raise ValueError("seed must be non-negative.")
    random.seed(seed)
    torch.manual_seed(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(deterministic, warn_only=True)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def derive_sample_seed(base_seed: int, sample_id: str) -> int:
    if base_seed < 0:
        raise ValueError("base_seed must be non-negative.")
    digest = hashlib.sha256(f"{base_seed}:{sample_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], byteorder="big")


def set_sample_seed(
    base_seed: int, sample_id: str, deterministic: bool = True
) -> None:
    set_random_seed(
        derive_sample_seed(base_seed, sample_id), deterministic=deterministic
    )
