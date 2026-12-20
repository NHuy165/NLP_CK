from src.benchmarks.core.benchmark_sample import BenchmarkSample
from src.pipeline.config.modules.enums import BenchmarkName

MC_METRICS = ("accuracy",)
QA_METRICS = ("em", "f1")

_BENCHMARK_METRICS: dict[BenchmarkName, tuple[str, ...]] = {
    BenchmarkName.MED_QA: MC_METRICS,
    BenchmarkName.VBENCH: MC_METRICS + QA_METRICS,
    BenchmarkName.VMLU: MC_METRICS,
    BenchmarkName.SEA_HELM: MC_METRICS + QA_METRICS,
    BenchmarkName.VI_GSM8K: MC_METRICS,
    BenchmarkName.VIMQA: QA_METRICS,
    BenchmarkName.VI_HERMES: QA_METRICS,
}


def metric_names_for_benchmark(
    benchmark_name: BenchmarkName,
    sample: BenchmarkSample | None = None,
) -> tuple[str, ...]:
    """Return applicable metric names; unlabeled samples are explicitly N/A."""
    if sample is not None and sample.answer_key is None:
        return ()
    if sample is not None and benchmark_name in {
        BenchmarkName.VBENCH,
        BenchmarkName.SEA_HELM,
    }:
        return MC_METRICS if sample.options else QA_METRICS
    return _BENCHMARK_METRICS[benchmark_name]
