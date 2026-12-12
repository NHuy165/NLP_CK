from pathlib import Path

from src.benchmarks.core.benchmark_sample import BenchmarkSample
from src.pipeline.config.modules.enums import BenchmarkName
from src.pipeline.factories.benchmark_factory import build_benchmark_loader


class BenchmarkCache:
    def __init__(self, cache_dir: Path | None) -> None:
        self._cache_dir = str(cache_dir) if cache_dir is not None else None
        self._samples_by_benchmark: dict[BenchmarkName, list[BenchmarkSample]] = {}

    def get_samples(
        self,
        benchmark_name: BenchmarkName,
        limit: int | None,
    ) -> list[BenchmarkSample]:
        if limit is not None:
            assert limit >= 1

        if benchmark_name not in self._samples_by_benchmark:
            loader = build_benchmark_loader(benchmark_name)
            self._samples_by_benchmark[benchmark_name] = loader.load(
                limit=None,
                cache_dir=self._cache_dir,
            )

        all_samples = self._samples_by_benchmark[benchmark_name]
        if limit is None:
            return list(all_samples)
        return all_samples[:limit]

    def clear(self) -> None:
        self._samples_by_benchmark.clear()
