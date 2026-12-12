import re

from src.evaluation.answer_extractor import AnswerExtractor


class MultipleChoiceAnswerExtractor(AnswerExtractor):
    def __init__(self, valid_choices: set[str]) -> None:
        assert len(valid_choices) >= 2
        assert all(len(c) == 1 and c.isalpha() and c.isupper() for c in valid_choices)
        self.valid_choices = set(valid_choices)
        self._choices_pattern = "".join(sorted(self.valid_choices))

    def extract(self, answer_segment: str) -> str | None:
        return self._extract_from_boxed(
            answer_segment
        ) or self._extract_from_answer_label(answer_segment)

    def _extract_from_boxed(self, text: str) -> str | None:
        boxed_matches = re.findall(
            r"\\?boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}",
            text,
        )
        if not boxed_matches:
            return None
        return self._parse_choice_from_content(boxed_matches[-1].strip())

    def _extract_from_answer_label(self, text: str) -> str | None:
        label_matches = re.findall(
            rf"\b(?i:final\s+answer(?:\s+is)?|answer(?:\s+is)?)\b[\s*]*[:\-]?[\s*]*(?i:option\s+)?[\(\$*]*([{self._choices_pattern}])(?![A-Za-z])",
            text,
        )
        if not label_matches:
            return None
        return label_matches[-1]

    def _parse_choice_from_content(self, content: str) -> str | None:
        cleaned = re.sub(
            r"\\(?:text|textbf|mathrm|mathbf)\{([^{}]*)\}",
            r"\1",
            content,
        ).strip()

        choice_match = re.match(
            rf"^(?i:option\s+)?[\(\$*]*([{self._choices_pattern}])(?![A-Za-z])",
            cleaned,
        )
        if choice_match:
            return choice_match.group(1)
        return None
