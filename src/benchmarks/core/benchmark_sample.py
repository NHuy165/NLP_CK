from dataclasses import dataclass


@dataclass(frozen=True)
class BenchmarkSample:
    sample_id: str
    question: str
    options: dict[str, str]
    answer_key: str | None
    context: str | None = None
    submission_id: str | int | None = None
    domain: str | None = None
