import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction

_LATEX_FRACTION_PATTERN = re.compile(
    r"^\\(?:d|t)?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}$",
    flags=re.IGNORECASE,
)
_PLAIN_FRACTION_PATTERN = re.compile(r"^([^/]+)/([^/]+)$")
_INTEGER_WITH_THOUSANDS_PATTERN = re.compile(
    r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?:[eE][+-]?\d+)?$"
)
_DECIMAL_PATTERN = re.compile(
    r"^[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?$"
)


def _prepare_numeric_text(answer: str) -> str:
    text = answer.strip()
    if len(text) >= 2 and text[0] == text[-1] == "$":
        text = text[1:-1].strip()
    text = text.replace("\\left", "").replace("\\right", "")
    text = text.replace("\\!", "").replace("\\,", " ").strip()
    text = text.replace("−", "-")
    return re.sub(r"\s+", " ", text)


def _parse_decimal(answer: str) -> Fraction | None:
    text = _prepare_numeric_text(answer)
    if " " in text:
        return None
    if not text or ("," in text and not _INTEGER_WITH_THOUSANDS_PATTERN.fullmatch(text)):
        # In particular, never guess whether "1,5" is a decimal comma.
        return None
    if "," in text:
        text = text.replace(",", "")
    if not _DECIMAL_PATTERN.fullmatch(text):
        return None
    try:
        return Fraction(Decimal(text))
    except (InvalidOperation, ValueError, ZeroDivisionError):
        return None


def parse_numeric_answer(answer: str) -> Fraction | None:
    """Parse an unambiguous numeric answer as an exact rational.

    Comma grouping is accepted only in valid thousands groups (for example
    ``1,000`` or ``12,345,678.5``). Other comma forms are deliberately rejected.
    """
    text = _prepare_numeric_text(answer)

    latex_fraction = _LATEX_FRACTION_PATTERN.fullmatch(text)
    if latex_fraction is not None:
        numerator_text, denominator_text = latex_fraction.groups()
    else:
        plain_fraction = _PLAIN_FRACTION_PATTERN.fullmatch(text)
        if plain_fraction is None:
            return _parse_decimal(text)
        numerator_text, denominator_text = plain_fraction.groups()

    numerator = _parse_decimal(numerator_text)
    denominator = _parse_decimal(denominator_text)
    if numerator is None or denominator is None or denominator == 0:
        return None
    return numerator / denominator


def numeric_answers_equal(predicted_answer: str, gold_answer: str) -> bool:
    predicted = parse_numeric_answer(predicted_answer)
    gold = parse_numeric_answer(gold_answer)
    return predicted is not None and gold is not None and predicted == gold
