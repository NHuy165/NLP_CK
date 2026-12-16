from abc import ABC, abstractmethod
from dataclasses import dataclass

from src.benchmarks.core.benchmark_sample import BenchmarkSample


@dataclass(frozen=True)
class BenchmarkSelection:
    split: str = "test"
    subset: str | None = None
    domain: str | None = None
    question_type: str | None = None


class BenchmarkLoader(ABC):
    @abstractmethod
    def load(
        self,
        limit: int | None,
        cache_dir: str | None,
        selection: BenchmarkSelection,
    ) -> list[BenchmarkSample]:
        pass
