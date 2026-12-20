from dataclasses import dataclass


@dataclass(frozen=True)
class ForcedAnswerConfig:
    enabled: bool = False
    inject_text: str = "</think>\n\nThe final answer is \\boxed{"
    token_limit: int = 128

    def __post_init__(self) -> None:
        if self.token_limit < 1:
            raise ValueError("Forced-answer token_limit must be at least 1.")
