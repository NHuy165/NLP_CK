import hashlib
import json
from dataclasses import asdict

from src.pipeline.config.pipeline_config import PipelineConfig


def build_run_name(config: PipelineConfig) -> str:
    serialized = json.dumps(asdict(config), sort_keys=True, separators=(",", ":"))
    config_hash = hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:8]

    parts = [
        config.benchmark_name.value.lower(),
        config.model.model_name.value.lower(),
        config.model.quantization.value.lower(),
        config.policy_name.value.lower(),
        config.stepper.latent_stepper_name.value.lower(),
        config.stepper.wrapper_name.value.lower(),
        f"seed{config.generation.seed}",
        config_hash,
    ]
    return "__".join(parts)
