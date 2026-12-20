import re

from src.benchmarks.core.benchmark_sample import BenchmarkSample
from src.evaluation.answer_extractor import AnswerExtractor
from src.evaluation.multiple_choice_answer_extractor import (
    MultipleChoiceAnswerExtractor,
)
from src.evaluation.qa_metrics import exact_match_score, token_f1_score

_SPECIAL_TOKEN_PATTERN = re.compile(r"<｜[^｜]+｜>|<\|[^|]+\|>|</s>")
_BOXED_START_PATTERN = re.compile(r"\\boxed\{")
_HASHED_ANSWER_PATTERN = re.compile(r"####\s*([^\r\n]+)")
_ANSWER_LABEL_PATTERN = re.compile(
    r"(?im)^\s*(?:final\s+answer|answer|đáp\s+án(?:\s+cuối\s+cùng)?|kết\s+quả)"
    r"\s*(?:(?:is|là)\s*)?[:=]?\s*(.+?)\s*$"
)
_AMBIGUOUS_ANSWER_PATTERN = re.compile(
    r"\b(?:maybe|perhaps|possibly|might\s+be|could\s+be|or|hoặc|không\s+chắc)\b",
    flags=re.IGNORECASE,
)


class ShortAnswerExtractor(AnswerExtractor):
    def __init__(self, think_end_text: str | None) -> None:
        self.think_end_text = think_end_text

    def extract(
        self,
        answer_segment: str,
        sample: BenchmarkSample | None = None,
    ) -> str | None:
        del sample
        text = answer_segment
        if self.think_end_text and self.think_end_text in text:
            text = text.rsplit(self.think_end_text, maxsplit=1)[-1]
        text = _SPECIAL_TOKEN_PATTERN.sub("", text).strip()
        if not text:
            return None

        boxed = self._boxed_contents(text)
        if boxed:
            content, is_closed = boxed[-1]
            if is_closed or not self._is_ambiguous(content):
                return self._clean(content)
            return None

        hashed = _HASHED_ANSWER_PATTERN.findall(text)
        if hashed:
            return self._clean(hashed[-1])

        labeled = _ANSWER_LABEL_PATTERN.findall(text)
        if labeled:
            return self._clean(labeled[-1])

        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines or self._is_ambiguous(lines[-1]):
            return None
        return self._clean(lines[-1])

    @staticmethod
    def _boxed_contents(text: str) -> list[tuple[str, bool]]:
        contents: list[tuple[str, bool]] = []
        for match in _BOXED_START_PATTERN.finditer(text):
            start = match.end()
            depth = 1
            index = start
            while index < len(text) and depth:
                if text[index] == "{":
                    depth += 1
                elif text[index] == "}":
                    depth -= 1
                index += 1
            if depth == 0:
                contents.append((text[start : index - 1], True))
            else:
                # A truncated final box still contains a usable answer when its
                # content itself is explicit (e.g. "\\boxed{42").
                contents.append((text[start:], False))
        return contents

    @staticmethod
    def _is_ambiguous(answer: str) -> bool:
        return "\n" in answer or bool(_AMBIGUOUS_ANSWER_PATTERN.search(answer))

    def is_correct(self, predicted_answer: str, gold_answer: str) -> bool:
        return bool(exact_match_score(predicted_answer, gold_answer))

    @staticmethod
    def _clean(answer: str) -> str | None:
        answer = re.sub(r"^\s*(?:\*+\s*|[-–—]\s+)", "", answer).strip()
        answer = answer.strip(" \t\r\n`\"'")
        return answer or None


class BenchmarkAnswerExtractor(AnswerExtractor):
    def __init__(self, think_end_text: str | None) -> None:
        self._multiple_choice = MultipleChoiceAnswerExtractor(
            valid_choices=set("ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
            think_end_text=think_end_text,
        )
        self._short_answer = ShortAnswerExtractor(think_end_text)

    def extract(
        self,
        answer_segment: str,
        sample: BenchmarkSample | None = None,
    ) -> str | None:
        if sample is not None and sample.options:
            return self._multiple_choice.extract(answer_segment, sample)
        return self._short_answer.extract(answer_segment, sample)

    def is_correct(self, predicted_answer: str, gold_answer: str) -> bool:
        if len(gold_answer.strip()) == 1 and gold_answer.strip().isalpha():
            return predicted_answer.strip().upper() == gold_answer.strip().upper()
        return self._short_answer.is_correct(predicted_answer, gold_answer)

    def score(
        self,
        predicted_answer: str,
        gold_answer: str,
        sample: BenchmarkSample | None = None,
    ) -> dict[str, float]:
        is_multiple_choice = (
            sample.options
            if sample is not None
            else len(gold_answer.strip()) == 1 and gold_answer.strip().isalpha()
        )
        if is_multiple_choice:
            return {"accuracy": float(self.is_correct(predicted_answer, gold_answer))}
        return {
            "em": exact_match_score(predicted_answer, gold_answer),
            "f1": token_f1_score(predicted_answer, gold_answer),
        }
