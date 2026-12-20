import hashlib
import json
from dataclasses import asdict

from src.pipeline.config.pipeline_config import PipelineConfig


def build_run_name(
    config: PipelineConfig,
    code_fingerprint: str | None = None,
) -> str:
    serialized_config = json.dumps(
        asdict(config), sort_keys=True, separators=(",", ":")
    )
    # Keep legacy names byte-for-byte stable when no fingerprint is supplied.
    serialized = (
        serialized_config
        if code_fingerprint is None
        else json.dumps(
            {"config": json.loads(serialized_config), "code": code_fingerprint},
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    config_hash = hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:8]

    parts = [
        config.benchmark_name.value.lower(),
        config.model.model_name.value.lower(),
        config.model.quantization.value.lower(),
        config.policy_name.value.lower(),
        config.stepper.latent_stepper_name.value.lower(),
        config.stepper.wrapper_name.value.lower(),
        config.implementation_profile.value.lower(),
        "ablation" if config.allow_ablation else "canonical",
        f"seed{config.generation.seed}",
        config_hash,
    ]
    return "__".join(parts)
