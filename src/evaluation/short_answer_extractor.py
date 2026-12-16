import re

from src.benchmarks.core.benchmark_sample import BenchmarkSample
from src.benchmarks.core.row_utils import normalize_text
from src.evaluation.answer_extractor import AnswerExtractor
from src.evaluation.multiple_choice_answer_extractor import (
    MultipleChoiceAnswerExtractor,
)

_SPECIAL_TOKEN_PATTERN = re.compile(r"<｜[^｜]+｜>|<\|[^|]+\|>|</s>")
_BOXED_START_PATTERN = re.compile(r"\\boxed\{")
_HASHED_ANSWER_PATTERN = re.compile(r"####\s*([^\r\n]+)")
_ANSWER_LABEL_PATTERN = re.compile(
    r"(?im)^\s*(?:final\s+answer|answer|đáp\s+án(?:\s+cuối\s+cùng)?|kết\s+quả)"
    r"\s*(?:(?:is|là)\s*)?[:=]?\s*(.+?)\s*$"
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
            return self._clean(boxed[-1])

        hashed = _HASHED_ANSWER_PATTERN.findall(text)
        if hashed:
            return self._clean(hashed[-1])

        labeled = _ANSWER_LABEL_PATTERN.findall(text)
        if labeled:
            return self._clean(labeled[-1])

        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return self._clean(lines[-1]) if lines else None

    @staticmethod
    def _boxed_contents(text: str) -> list[str]:
        contents: list[str] = []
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
                contents.append(text[start : index - 1])
        return contents

    def is_correct(self, predicted_answer: str, gold_answer: str) -> bool:
        predicted = re.sub(r"(?<=\d),(?=\d)", "", predicted_answer)
        gold = re.sub(r"(?<=\d),(?=\d)", "", gold_answer)
        return normalize_text(predicted) == normalize_text(gold)

    @staticmethod
    def _clean(answer: str) -> str | None:
        answer = re.sub(r"^\s*[-*]\s*", "", answer).strip()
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
            return self._multiple_choice.extract(answer_segment)
        return self._short_answer.extract(answer_segment)

    def is_correct(self, predicted_answer: str, gold_answer: str) -> bool:
        if len(gold_answer.strip()) == 1 and gold_answer.strip().isalpha():
            return predicted_answer.strip().upper() == gold_answer.strip().upper()
        return self._short_answer.is_correct(predicted_answer, gold_answer)
