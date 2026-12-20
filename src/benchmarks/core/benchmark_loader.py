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
    dataset_id: str = "unknown"
    dataset_revision: str = "unknown"
    submission_name: str = "submission"
    submission_metadata: dict[str, object] = {}

    def dataset_identity(self) -> dict[str, str]:
        """Return immutable source information for evaluation manifests."""
        return {
            "id": self.dataset_id,
            "revision": self.dataset_revision,
        }

    @abstractmethod
    def load(
        self,
        limit: int | None,
        cache_dir: str | None,
        selection: BenchmarkSelection,
    ) -> list[BenchmarkSample]:
        pass
