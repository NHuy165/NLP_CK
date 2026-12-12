from src.pipeline.config.pipeline_config import PipelineConfig


def build_run_name(config: PipelineConfig) -> str:
    parts = [
        config.benchmark_name.value.lower(),
        config.model.model_name.value.lower(),
        config.model.quantization.value.lower(),
        config.policy_name.value.lower(),
        config.stepper.latent_stepper_name.value.lower(),
        config.stepper.wrapper_name.value.lower(),
        f"seed{config.generation.seed}",
    ]
    return "__".join(parts)
