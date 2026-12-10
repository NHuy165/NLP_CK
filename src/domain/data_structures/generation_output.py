from dataclasses import dataclass, field
from typing import Any


@dataclass
class GenerationOutput:
    text: str
    explicit_tokens: int
    latent_steps: int
    metadata: dict[str, Any] = field(default_factory=dict)
