import argparse
from collections.abc import Callable
from enum import Enum
from typing import TypeVar

E = TypeVar("E", bound=Enum)


def format_enum_choices(enum_cls: type[Enum]) -> str:
    return ", ".join(member.value.lower().replace("_", "-") for member in enum_cls)


def make_enum_parser(enum_cls: type[E]) -> Callable[[str], E]:
    def _parse(raw_value: str) -> E:
        normalized = raw_value.strip().replace("-", "_").replace(".", "_").upper()
        try:
            return enum_cls(normalized)
        except ValueError as exc:
            valid_choices = format_enum_choices(enum_cls)
            raise argparse.ArgumentTypeError(
                f"Invalid value {raw_value!r}. Expected one of: {valid_choices}"
            ) from exc

    return _parse
