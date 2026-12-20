import logging
import sys

from src.pipeline.cli.argument_parser import build_argument_parser
from src.pipeline.cli.config_builder import build_pipeline_and_execution_options
from src.pipeline.orchestration.benchmark_cache import BenchmarkCache
from src.pipeline.orchestration.experiment_orchestrator import ExperimentOrchestrator
from src.pipeline.orchestration.manifest import compute_source_fingerprint
from src.pipeline.orchestration.model_cache import ModelCache
from src.pipeline.orchestration.run_naming import build_run_name


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def run_cli(argv: list[str]) -> None:
    configure_logging()
    parser = build_argument_parser()
    args = parser.parse_args(argv)

    config, options = build_pipeline_and_execution_options(args)
    run_dir = (
        options.run_dir
        if options.run_dir is not None
        else options.output_root / build_run_name(config, compute_source_fingerprint())
    )

    model_cache = ModelCache(cache_dir=options.model_cache_dir)
    benchmark_cache = BenchmarkCache(cache_dir=options.data_cache_dir)
    orchestrator = ExperimentOrchestrator(
        model_cache=model_cache,
        benchmark_cache=benchmark_cache,
    )

    try:
        orchestrator.run(
            config=config,
            run_dir=run_dir,
            limit=options.limit,
            rescore_only=options.rescore_only,
        )
    finally:
        model_cache.clear()
        benchmark_cache.clear()


def main() -> None:
    run_cli(sys.argv[1:])


if __name__ == "__main__":
    main()
