from dataclasses import dataclass

import torch
from transformers.cache_utils import Cache

from src.domain.interfaces.data_payload import DataPayload


@dataclass(frozen=True)
class TorchDataPayload(DataPayload):
    data: torch.Tensor | Cache

    def as_tensor(self) -> torch.Tensor:
        assert isinstance(self.data, torch.Tensor)
        return self.data

    def as_cache(self) -> Cache:
        assert isinstance(self.data, Cache)
        return self.data
