from dataclasses import dataclass

DEFAULT_CROSS_TRIGGER_KEYWORDS: tuple[str, ...] = (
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


@dataclass(frozen=True)
class CrossThinkingPolicyConfig:
    """Switching rules for explicit <-> latent Cross-Thinking.

    Logical/discourse trigger keywords switch explicit reasoning into latent
    reasoning immediately after the trigger token.  During latent reasoning,
    the policy switches back to explicit decoding when the KL divergence
    between the incoming latent embedding and the expected output soft
    embedding is below ``embedding_kl_threshold``.
    """

    embedding_kl_threshold: float = 0.1
    embedding_kl_temperature: float = 0.05
    min_latent_steps: int = 1
    max_latent_steps: int | None = None
    trigger_keywords: tuple[str, ...] = DEFAULT_CROSS_TRIGGER_KEYWORDS

    def __post_init__(self) -> None:
        if self.embedding_kl_threshold < 0.0:
            raise ValueError("embedding_kl_threshold must be non-negative.")
        if self.embedding_kl_temperature <= 0.0:
            raise ValueError("embedding_kl_temperature must be positive.")
        if self.min_latent_steps < 1:
            raise ValueError("min_latent_steps must be at least 1.")
        if self.max_latent_steps is not None and self.max_latent_steps < 1:
            raise ValueError("max_latent_steps must be None or at least 1.")
        normalized = tuple(
            keyword.strip().casefold()
            for keyword in self.trigger_keywords
            if keyword.strip()
        )
        if any(" " in keyword for keyword in normalized):
            raise ValueError(
                "Cross-Thinking trigger keywords must be single tokenizer words; "
                "multi-word phrases are not supported."
            )
        object.__setattr__(self, "trigger_keywords", tuple(dict.fromkeys(normalized)))
