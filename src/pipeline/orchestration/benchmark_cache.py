from pathlib import Path

from src.benchmarks.core.benchmark_loader import BenchmarkSelection
from src.benchmarks.core.benchmark_sample import BenchmarkSample
from src.pipeline.config.modules.enums import BenchmarkName
from src.pipeline.factories.benchmark_factory import build_benchmark_loader


class BenchmarkCache:
    def __init__(self, cache_dir: Path | None) -> None:
        self._cache_dir = str(cache_dir) if cache_dir is not None else None
        self._samples_by_benchmark: dict[
            tuple[BenchmarkName, BenchmarkSelection], list[BenchmarkSample]
        ] = {}

    def get_samples(
        self,
        benchmark_name: BenchmarkName,
        limit: int | None,
        selection: BenchmarkSelection = BenchmarkSelection(),
    ) -> list[BenchmarkSample]:
        if limit is not None:
            assert limit >= 1

        cache_key = (benchmark_name, selection)
        if cache_key not in self._samples_by_benchmark:
            loader = build_benchmark_loader(benchmark_name)
            self._samples_by_benchmark[cache_key] = loader.load(
                limit=None,
                cache_dir=self._cache_dir,
                selection=selection,
            )

        all_samples = self._samples_by_benchmark[cache_key]
        if limit is None:
            return list(all_samples)
        return all_samples[:limit]

    def clear(self) -> None:
        self._samples_by_benchmark.clear()
