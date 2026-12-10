from dataclasses import dataclass, field

from src.domain.data_structures.thinking_mode import ThinkingMode


@dataclass
class PolicyDecision:
    mode: ThinkingMode
    inject_token_ids: list[int] = field(default_factory=list)
