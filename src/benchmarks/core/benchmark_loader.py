from abc import ABC, abstractmethod

from src.benchmarks.core.benchmark_sample import BenchmarkSample


class BenchmarkLoader(ABC):
    @abstractmethod
    def load(
        self,
        limit: int | None,
        cache_dir: str | None,
    ) -> list[BenchmarkSample]:
        pass
