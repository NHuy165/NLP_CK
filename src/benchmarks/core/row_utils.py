import re
import unicodedata
from collections.abc import Mapping, Sequence


def first_text(row: Mapping[str, object], *keys: str) -> str:
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise ValueError(f"Dataset row is missing a non-empty text field: {keys!r}")


def normalize_options(value: object) -> dict[str, str]:
    if isinstance(value, Mapping):
        return {
            str(key).strip().upper(): str(option).strip()
            for key, option in value.items()
            if str(key).strip() and str(option).strip()
        }

    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return {}

    options: dict[str, str] = {}
    for index, option in enumerate(value):
        text = str(option).strip()
        match = re.match(r"^([A-Z])[\.\):]\s*(.+)$", text, flags=re.IGNORECASE)
        if match:
            key, label = match.group(1).upper(), match.group(2).strip()
        else:
            key, label = chr(ord("A") + index), text
        if label:
            options[key] = label
    return options


def normalize_text(value: str) -> str:
    normalized = unicodedata.normalize("NFC", value).casefold()
    normalized = re.sub(r"[^\w\s]", " ", normalized, flags=re.UNICODE)
    return " ".join(normalized.split())


def answer_text(value: object) -> str | None:
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, Mapping):
        text = value.get("text")
        if isinstance(text, str):
            return text.strip() or None
        if isinstance(text, Sequence) and not isinstance(text, (str, bytes)):
            return str(text[0]).strip() if text else None
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return str(value[0]).strip() if value else None
    return None


def flatten_context(value: object) -> str | None:
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, Mapping):
        titles = value.get("title")
        sentences = value.get("sentences")
        if isinstance(sentences, Sequence) and not isinstance(sentences, (str, bytes)):
            blocks: list[str] = []
            for index, paragraph in enumerate(sentences):
                title = None
                if isinstance(titles, Sequence) and not isinstance(titles, (str, bytes)):
                    if index < len(titles):
                        title = str(titles[index]).strip()
                if isinstance(paragraph, Sequence) and not isinstance(
                    paragraph, (str, bytes)
                ):
                    text = " ".join(str(item).strip() for item in paragraph if item)
                else:
                    text = str(paragraph).strip()
                if text:
                    blocks.append(f"{title}: {text}" if title else text)
            return "\n\n".join(blocks) or None

        parts = [
            text
            for item in value.values()
            if (text := flatten_context(item)) is not None
        ]
        return "\n\n".join(parts) or None
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        parts = [
            text
            for item in value
            if (text := flatten_context(item)) is not None
        ]
        return "\n\n".join(parts) or None
    return None
