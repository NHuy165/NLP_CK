import unicodedata
from dataclasses import dataclass

from src.pipeline.config.modules.enums import CrossTriggerPreset

EN_CROSS_TRIGGER_KEYWORDS: tuple[str, ...] = (
    "wait",
    "however",
    "unless",
    "thus",
    "suppose",
    "assume",
    "given",
    "define",
    "since",
    "because",
    "also",
    "therefore",
    "but",
    "alternatively",
    "although",
    "though",
    "yet",
    "hence",
    "otherwise",
    "instead",
)

VI_CROSS_TRIGGER_KEYWORDS: tuple[str, ...] = (
    "tuy nhiên",
    "do đó",
    "vì vậy",
    "vì thế",
    "thế thì",
    "trừ khi",
    "giả sử",
    "giả định",
    "cho rằng",
    "mặt khác",
    "ngược lại",
    "hơn nữa",
    "ngoài ra",
    "bởi vì",
    "tại vì",
    "suy ra",
    "khi đó",
    "chờ đã",
    "khoan đã",
    "nhưng",
    "nếu",
    "vậy",
)

CROSS_TRIGGER_PRESETS: dict[CrossTriggerPreset, tuple[str, ...]] = {
    CrossTriggerPreset.EN: EN_CROSS_TRIGGER_KEYWORDS,
    CrossTriggerPreset.VI: VI_CROSS_TRIGGER_KEYWORDS,
    CrossTriggerPreset.BILINGUAL: (
        *VI_CROSS_TRIGGER_KEYWORDS,
        *EN_CROSS_TRIGGER_KEYWORDS,
    ),
    CrossTriggerPreset.NONE: (),
}

# Backward-compatible public default: the repository now defaults to bilingual.
DEFAULT_CROSS_TRIGGER_KEYWORDS: tuple[str, ...] = CROSS_TRIGGER_PRESETS[
    CrossTriggerPreset.BILINGUAL
]


def normalize_trigger_keyword(keyword: str) -> str:
    normalized = unicodedata.normalize("NFC", keyword).strip().casefold()
    return " ".join(normalized.split())


@dataclass(frozen=True)
class CrossThinkingPolicyConfig:
    """Switching rules for explicit <-> latent Cross-Thinking.

    Logical/discourse trigger phrases switch explicit reasoning into latent
    reasoning immediately after the final token of the phrase.  During latent
    reasoning, the policy switches back to explicit decoding when the KL
    divergence between the incoming latent embedding and the expected output
    soft embedding is below ``embedding_kl_threshold``.
    """

    embedding_kl_threshold: float = 0.1
    embedding_kl_temperature: float = 0.05
    min_latent_steps: int = 1
    max_latent_steps: int | None = None
    trigger_preset: CrossTriggerPreset = CrossTriggerPreset.BILINGUAL
    trigger_keywords: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.embedding_kl_threshold < 0.0:
            raise ValueError("embedding_kl_threshold must be non-negative.")
        if self.embedding_kl_temperature <= 0.0:
            raise ValueError("embedding_kl_temperature must be positive.")
        if self.min_latent_steps < 1:
            raise ValueError("min_latent_steps must be at least 1.")
        if self.max_latent_steps is not None and self.max_latent_steps < 1:
            raise ValueError("max_latent_steps must be None or at least 1.")
        if not isinstance(self.trigger_preset, CrossTriggerPreset):
            object.__setattr__(
                self,
                "trigger_preset",
                CrossTriggerPreset(str(self.trigger_preset).upper()),
            )
        normalized = tuple(
            normalize_trigger_keyword(keyword)
            for keyword in self.trigger_keywords
            if normalize_trigger_keyword(keyword)
        )
        object.__setattr__(self, "trigger_keywords", tuple(dict.fromkeys(normalized)))

    def effective_trigger_keywords(self) -> tuple[str, ...]:
        """Preset phrases plus user-supplied custom keywords (deduplicated)."""
        combined = (
            *CROSS_TRIGGER_PRESETS[self.trigger_preset],
            *self.trigger_keywords,
        )
        return tuple(
            dict.fromkeys(normalize_trigger_keyword(keyword) for keyword in combined)
        )
