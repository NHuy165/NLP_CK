from dataclasses import dataclass


@dataclass(frozen=True)
class ForcedAnswerConfig:
    inject_text: str = "</think>\n\nThe final answer is \\boxed{"
    token_limit: int = 128

    def __post_init__(self) -> None:
        assert self.token_limit >= 1
