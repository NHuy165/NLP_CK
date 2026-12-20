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
        self._dataset_revisions: dict[
            tuple[BenchmarkName, BenchmarkSelection], str | None
        ] = {}
        self._dataset_identities: dict[
            tuple[BenchmarkName, BenchmarkSelection], dict[str, str | None]
        ] = {}

    def get_samples(
        self,
        benchmark_name: BenchmarkName,
        limit: int | None,
        selection: BenchmarkSelection = BenchmarkSelection(),
    ) -> list[BenchmarkSample]:
        if limit is not None and limit <= 0:
            raise ValueError("limit must be at least 1 when provided.")

        cache_key = (benchmark_name, selection)
        if cache_key not in self._samples_by_benchmark:
            loader = build_benchmark_loader(benchmark_name)
            self._samples_by_benchmark[cache_key] = loader.load(
                limit=None,
                cache_dir=self._cache_dir,
                selection=selection,
            )
            revision = getattr(loader, "dataset_revision", None)
            if revision is None:
                revision = getattr(loader, "revision", None)
            self._dataset_revisions[cache_key] = (
                str(revision) if revision is not None else None
            )

        all_samples = self._samples_by_benchmark[cache_key]
        if limit is None:
            return list(all_samples)
        return all_samples[:limit]

    def get_dataset_revision(
        self,
        benchmark_name: BenchmarkName,
        selection: BenchmarkSelection = BenchmarkSelection(),
    ) -> str | None:
        """Return a loader-exposed revision, if the loader provides one."""
        return self._dataset_revisions.get((benchmark_name, selection))

    def clear(self) -> None:
        self._samples_by_benchmark.clear()
        self._dataset_revisions.clear()
