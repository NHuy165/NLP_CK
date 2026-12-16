import re

from src.benchmarks.core.benchmark_sample import BenchmarkSample
from src.evaluation.answer_extractor import AnswerExtractor

_SPECIAL_TOKEN_PATTERN = re.compile(r"<｜[^｜]+｜>|<\|[^|]+\|>|</s>")
_BOXED_START_PATTERN = re.compile(r"\\?boxed\{")
_LATEX_TEXT_WRAPPER_PATTERN = re.compile(
    r"\\(?:text|textbf|mathrm|mathbf|operatorname)\{([^{}]*)\}"
)
_UNCLOSED_LATEX_WRAPPER_PREFIX_PATTERN = re.compile(
    r"^(?:\\(?:text|textbf|mathrm|mathbf|operatorname)\{\s*)+"
)


class MultipleChoiceAnswerExtractor(AnswerExtractor):
    def __init__(
        self,
        valid_choices: set[str],
        think_end_text: str | None,
    ) -> None:
        assert len(valid_choices) >= 2
        assert all(len(c) == 1 and c.isalpha() and c.isupper() for c in valid_choices)
        self.valid_choices = set(valid_choices)
        self.think_end_text = think_end_text

        uppercase_choices = "".join(sorted(self.valid_choices))
        choices = uppercase_choices + uppercase_choices.lower()
        non_choice_suffix = r"(?![A-Za-z0-9]|[-/][A-Za-z0-9]|\.[ \t]*[a-z])"

        self._boxed_choice_pattern = re.compile(
            rf"^(?i:(?:option|choice|letter)\s+)?[\(\[\$*]*([{choices}])[\)\]\$*]*"
            r"(?:$|[\:\)\s]|[\.\-](?![A-Za-z0-9]|[ \t]*[a-z]))"
        )
        self._label_prefix_pattern = re.compile(
            r"\b(?i:(?:final|correct|best|most\s+likely|most\s+appropriate|right)\s+(?:answer|option|choice)"
            r"|answer(?:\s+choice)?)"
            r"(?:\s+(?i:is|would\s+be|should\s+be))?"
            r"[\s*]*[:\-]?[\s*]*"
            r"(?:(?i:(?:the\s+)?(?:option|choice|letter))\s+)?"
            r"[\(\[\$*]*"
            rf"([{choices}])"
            rf"{non_choice_suffix}"
        )
        self._label_suffix_pattern = re.compile(
            r"(?:(?i:option|choice)\s+)?[\(\[\$*]*"
            rf"\b([{choices}])\b"
            r"[\)\]\$*]*"
            r"\s+(?i:is\s+(?:the\s+)?(?:correct|best|right|most\s+(?:likely|appropriate))(?:\s+(?:answer|option|choice))?)"
        )
        self._standalone_pattern = re.compile(
            rf"^(?i:(?:option|choice)\s+)?(?:\\\()?[\(\[\$*]*([{choices}])[\)\]\$*\.]*(?:\\\))?$"
        )
        self._leading_option_word_pattern = re.compile(
            rf"^(?i:(?:option|choice)\s+)[\(\[\$*]*([{choices}]){non_choice_suffix}"
        )
        self._leading_wrapped_pattern = re.compile(
            rf"^(?:\\\(|[\(\[\$*]+)([{choices}])(?:\\\)|[\)\]\$*]+){non_choice_suffix}"
        )
        self._leading_punctuated_pattern = re.compile(
            rf"^[\$*]*([{choices}])(?:\.(?![ \t]*[a-z]|[A-Za-z0-9])|[\)\:]|\s+[\-\–\—]\s+)(?![a-z0-9])"
        )

    def extract(
        self,
        answer_segment: str,
        sample: BenchmarkSample | None = None,
    ) -> str | None:
        del sample
        if self.think_end_text and self.think_end_text in answer_segment:
            for segment in reversed(answer_segment.split(self.think_end_text)):
                extracted = self._extract_from_segment(segment)
                if extracted is not None:
                    return extracted
            return None

        return self._extract_from_segment(answer_segment)

    def _extract_from_segment(self, segment: str) -> str | None:
        cleaned = _SPECIAL_TOKEN_PATTERN.sub("", segment).strip()
        if not cleaned:
            return None

        return (
            self._extract_from_boxed(cleaned)
            or self._extract_from_answer_label(cleaned)
            or self._extract_from_leading_choice(cleaned)
            or self._extract_from_trailing_standalone_line(cleaned)
        )

    def _extract_from_boxed(self, text: str) -> str | None:
        closed_matches: list[str] = []
        unclosed_matches: list[str] = []

        for match in _BOXED_START_PATTERN.finditer(text):
            start = match.end()
            depth = 1
            idx = start
            while idx < len(text) and depth > 0:
                if text[idx] == "{":
                    depth += 1
                elif text[idx] == "}":
                    depth -= 1
                idx += 1

            if depth == 0:
                closed_matches.append(text[start : idx - 1])
            else:
                unclosed_matches.append(text[start:])

        if closed_matches:
            return self._parse_choice_from_content(closed_matches[-1])
        if unclosed_matches:
            return self._parse_choice_from_content(unclosed_matches[-1])
        return None

    def _extract_from_answer_label(self, text: str) -> str | None:
        prefix_matches = self._label_prefix_pattern.findall(text)
        if prefix_matches:
            return prefix_matches[-1].upper()

        suffix_matches = self._label_suffix_pattern.findall(text)
        if suffix_matches:
            return suffix_matches[-1].upper()

        return None

    def _extract_from_leading_choice(self, text: str) -> str | None:
        for pattern in (
            self._standalone_pattern,
            self._leading_option_word_pattern,
            self._leading_wrapped_pattern,
            self._leading_punctuated_pattern,
        ):
            match = pattern.match(text)
            if match:
                return match.group(1).upper()
        return None

    def _extract_from_trailing_standalone_line(self, text: str) -> str | None:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            return None
        match = self._standalone_pattern.match(lines[-1])
        if match:
            return match.group(1).upper()
        return None

    def _parse_choice_from_content(self, content: str) -> str | None:
        cleaned = content.strip()
        prev = None
        while cleaned != prev:
            prev = cleaned
            cleaned = _LATEX_TEXT_WRAPPER_PATTERN.sub(r"\1", cleaned).strip()

        cleaned = _UNCLOSED_LATEX_WRAPPER_PREFIX_PATTERN.sub("", cleaned).strip()

        choice_match = self._boxed_choice_pattern.match(cleaned)
        if choice_match:
            return choice_match.group(1).upper()
        return None
