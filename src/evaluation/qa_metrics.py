import unicodedata
from collections import Counter


def normalize_qa_answer(answer: str) -> str:
    """Normalize an answer without discarding Vietnamese diacritics or numbers."""
    normalized = unicodedata.normalize("NFC", answer).casefold()
    normalized = "".join(
        " " if unicodedata.category(character).startswith("P") else character
        for character in normalized
    )
    return " ".join(normalized.split())


def exact_match_score(predicted_answer: str, gold_answer: str) -> float:
    return float(normalize_qa_answer(predicted_answer) == normalize_qa_answer(gold_answer))


def token_f1_score(predicted_answer: str, gold_answer: str) -> float:
    predicted_tokens = normalize_qa_answer(predicted_answer).split()
    gold_tokens = normalize_qa_answer(gold_answer).split()

    if not predicted_tokens or not gold_tokens:
        return float(predicted_tokens == gold_tokens)

    common = Counter(predicted_tokens) & Counter(gold_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0

    precision = overlap / len(predicted_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)
