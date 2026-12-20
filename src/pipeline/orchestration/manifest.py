"""Build and validate reproducibility manifests for experiment run directories."""

from __future__ import annotations

import hashlib
import inspect
import json
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from src.benchmarks.core.benchmark_sample import BenchmarkSample
from src.pipeline.config.pipeline_config import PipelineConfig
from src.pipeline.orchestration.environment import (
    collect_environment,
    collect_package_versions,
)

MANIFEST_SCHEMA_VERSION = 1
MANIFEST_FILENAME = "manifest.json"
REDACTED = "<redacted>"
GENERATION_DEPENDENCIES = (
    "torch",
    "transformers",
    "tokenizers",
    "accelerate",
    "datasets",
    "safetensors",
    "bitsandbytes",
)
PromptFormatter = Callable[[BenchmarkSample], str]

_SECRET_KEY_PARTS = {
    "authorization",
    "credential",
    "credentials",
    "passwd",
    "password",
    "secret",
}
_SECRET_KEYS = {
    "access_key",
    "api_key",
    "apikey",
    "auth_token",
    "hf_token",
    "private_key",
    "token",
}


def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def json_value(value: Any) -> Any:
    """Convert config/sample values to deterministic JSON-compatible values."""
    if is_dataclass(value) and not isinstance(value, type):
        return json_value(asdict(value))
    if isinstance(value, Enum):
        return json_value(value.value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [json_value(item) for item in value]
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="strict")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Cannot serialize {type(value).__name__} in a run manifest.")


def redact_secrets(value: Any) -> Any:
    """Redact secret-like configuration fields while preserving the full shape."""
    if isinstance(value, Mapping):
        return {
            str(key): REDACTED if _is_secret_key(str(key)) else redact_secrets(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact_secrets(item) for item in value]
    return value


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def fingerprint(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def serialize_config(config: PipelineConfig) -> dict[str, Any]:
    serialized = json_value(config)
    if not isinstance(serialized, dict):
        raise TypeError("PipelineConfig must serialize to a JSON object.")
    return redact_secrets(serialized)


def compute_source_fingerprint(root: Path | None = None) -> str:
    """Hash source contents and relative names; timestamps and paths do not matter."""
    repository_root = root if root is not None else project_root()
    source_root = repository_root / "src"
    files = sorted(
        (path for path in source_root.rglob("*.py") if path.is_file()),
        key=lambda path: path.relative_to(repository_root).as_posix(),
    )
    if not files:
        raise ValueError(f"No Python source files found under {source_root}.")

    digest = hashlib.sha256()
    for path in files:
        relative_name = path.relative_to(repository_root).as_posix().encode("utf-8")
        contents = path.read_bytes()
        digest.update(len(relative_name).to_bytes(4, "big"))
        digest.update(relative_name)
        digest.update(len(contents).to_bytes(8, "big"))
        digest.update(contents)
    return digest.hexdigest()


def compute_evaluator_version(root: Path | None = None) -> str:
    """Fingerprint evaluator implementations and the factory that selects them."""
    repository_root = root if root is not None else project_root()
    files = list((repository_root / "src" / "evaluation").rglob("*.py"))
    files.append(repository_root / "src" / "pipeline" / "factories" / "benchmark_factory.py")
    return _fingerprint_files(repository_root, files)


def compute_prompt_version(
    prompt_formatter: PromptFormatter,
    root: Path | None = None,
) -> str:
    repository_root = root if root is not None else project_root()
    files: list[Path] = []
    try:
        source_file = inspect.getsourcefile(prompt_formatter)
    except (TypeError, OSError):
        source_file = None
    if source_file is not None:
        files.append(Path(source_file))
    files.append(repository_root / "src" / "pipeline" / "factories" / "benchmark_factory.py")
    return _fingerprint_files(repository_root, files)


def sample_input_payload(
    sample: BenchmarkSample,
    prompt_formatter: PromptFormatter,
) -> dict[str, Any]:
    """Include every prompt/evaluation-relevant field, including the gold label."""
    return {
        "sample_id": sample.sample_id,
        "question": sample.question,
        "options": json_value(sample.options),
        "context": sample.context,
        "gold": sample.answer_key,
        "submission_id": json_value(sample.submission_id),
        "domain": sample.domain,
        "prompt": prompt_formatter(sample),
    }


def sample_input_hash(
    sample: BenchmarkSample,
    prompt_formatter: PromptFormatter,
) -> str:
    return fingerprint(sample_input_payload(sample, prompt_formatter))


def selection_payload(
    config: PipelineConfig,
    limit: int | None,
    sample_ids: Sequence[str],
) -> dict[str, Any]:
    return {
        "benchmark": config.benchmark_name.value,
        "split": config.benchmark_split,
        "subset": config.benchmark_subset,
        "domain": config.benchmark_domain,
        "question_type": config.benchmark_type,
        "limit": limit,
        "sample_ids": list(sample_ids),
    }


def build_run_manifest(
    config: PipelineConfig,
    limit: int | None,
    samples: Sequence[BenchmarkSample],
    prompt_formatter: PromptFormatter,
    *,
    dataset_revision: str | None = None,
) -> dict[str, Any]:
    serialized_config = serialize_config(config)
    model_revision = _first_attribute(
        config.model,
        ("model_revision", "revision"),
    )
    if dataset_revision is None:
        configured_revision = _first_attribute(
            config,
            ("dataset_revision", "benchmark_revision"),
        )
        dataset_revision = str(configured_revision) if configured_revision else None

    sample_ids = [sample.sample_id for sample in samples]
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("Current benchmark selection contains duplicate sample IDs.")
    package_versions = collect_package_versions()

    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": serialized_config,
        "config_fingerprint": fingerprint(serialized_config),
        "selection": selection_payload(config, limit, sample_ids),
        "model": {
            "name": config.model.model_name.value,
            "revision": str(model_revision) if model_revision is not None else None,
        },
        "model_revision": str(model_revision) if model_revision is not None else None,
        "dataset": {
            "name": config.benchmark_name.value,
            "revision": dataset_revision,
        },
        "dataset_revision": dataset_revision,
        "prompt_formatter": _callable_name(prompt_formatter),
        "prompt_version": compute_prompt_version(prompt_formatter),
        "evaluator": "build_answer_extractor/rescore_sample_result",
        "evaluator_version": compute_evaluator_version(),
        "git_commit": _git_commit(),
        "git_dirty": _git_dirty(),
        "source_fingerprint": compute_source_fingerprint(),
        "package_versions": package_versions,
        "dependency_versions": _generation_dependency_versions(package_versions),
        "environment": collect_environment(),
        "input_hashes": {
            sample.sample_id: sample_input_hash(sample, prompt_formatter)
            for sample in samples
        },
    }


def validate_manifest_compatibility(
    existing: Mapping[str, Any],
    current: Mapping[str, Any],
    *,
    rescore_only: bool,
) -> None:
    """Reject unsafe reuse; re-scoring may deliberately change evaluator/code."""
    if existing.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            "Unsupported or missing manifest schema version; refusing to resume. "
            "Use a new run directory."
        )

    _require_same(existing, current, "config_fingerprint", "configuration")
    _require_same(existing, current, "config", "configuration")
    _require_same(existing, current, "model_revision", "model revision")
    _require_same(existing, current, "dataset_revision", "dataset revision")

    if rescore_only:
        # Re-scoring exists specifically to replace answers/correctness after an
        # evaluator change. Input hashes are checked separately by the caller;
        # generation provenance remains recorded in the original manifest.
        return

    existing_dependencies = existing.get(
        "dependency_versions",
        _generation_dependency_versions(
            existing.get("package_versions")
            if isinstance(existing.get("package_versions"), Mapping)
            else {}
        ),
    )
    if existing_dependencies != current.get("dependency_versions"):
        raise ValueError(
            "Generation dependency versions changed; refusing to reuse results. "
            "Use a new run directory with the original environment."
        )

    if existing.get("prompt_version") != current.get("prompt_version"):
        raise ValueError(
            "Prompt implementation changed; refusing to reuse generated results. "
            "Use a new run directory."
        )
    if existing.get("evaluator_version") != current.get("evaluator_version"):
        raise ValueError(
            "Evaluator implementation changed; refusing to trust stored correctness "
            "or reuse generation in a normal run. Use rescore_only=True after "
            "validating unchanged inputs, or use a new run directory."
        )
    if existing.get("source_fingerprint") != current.get("source_fingerprint"):
        raise ValueError(
            "Source code fingerprint changed; refusing to resume or reuse generated "
            "results. Use a new run directory, or rescore_only=True for unchanged "
            "generated text and inputs."
        )


def validate_input_hashes(
    manifest: Mapping[str, Any],
    samples: Sequence[BenchmarkSample],
    prompt_formatter: PromptFormatter,
) -> dict[str, str]:
    """Validate known samples and return hashes merged with any new samples."""
    stored_hashes = manifest.get("input_hashes")
    if not isinstance(stored_hashes, Mapping):
        raise ValueError(
            "Manifest has no valid input_hashes mapping; refusing to resume. "
            "Use a new run directory."
        )

    merged = {str(key): str(value) for key, value in stored_hashes.items()}
    for sample in samples:
        current_hash = sample_input_hash(sample, prompt_formatter)
        previous_hash = stored_hashes.get(sample.sample_id)
        if previous_hash is not None and previous_hash != current_hash:
            raise ValueError(
                f"Input fingerprint mismatch for sample {sample.sample_id!r}; "
                "question/options/context/gold/prompt data changed. Refusing to "
                "reuse generation or correctness. Use a new run directory."
            )
        merged[sample.sample_id] = current_hash
    return merged


def validate_common_prefix(
    manifest: Mapping[str, Any],
    current_sample_ids: Sequence[str],
) -> None:
    selection = manifest.get("selection")
    if not isinstance(selection, Mapping):
        raise ValueError("Manifest selection is missing or malformed; refusing to resume.")
    previous_ids = selection.get("sample_ids")
    if not isinstance(previous_ids, list) or not all(
        isinstance(sample_id, str) for sample_id in previous_ids
    ):
        raise ValueError("Manifest selection sample_ids are missing or malformed.")

    shared_length = min(len(previous_ids), len(current_sample_ids))
    if previous_ids[:shared_length] != list(current_sample_ids[:shared_length]):
        raise ValueError(
            "Benchmark selection/order is not a compatible common prefix of the "
            "existing run. Refusing to resume; use a new run directory."
        )


def preserve_generation_provenance(
    existing: Mapping[str, Any],
    current: dict[str, Any],
) -> dict[str, Any]:
    """Record re-score runtime without relabeling old generation as new-code output."""
    preserved = dict(current)
    for key in (
        "git_commit",
        "git_dirty",
        "source_fingerprint",
        "prompt_formatter",
        "prompt_version",
    ):
        preserved[key] = existing.get(key)
    preserved["last_rescore"] = {
        "timestamp": current["created_at"],
        "git_commit": current.get("git_commit"),
        "git_dirty": current.get("git_dirty"),
        "source_fingerprint": current.get("source_fingerprint"),
        "prompt_version": current.get("prompt_version"),
        "evaluator_version": current.get("evaluator_version"),
        "package_versions": current.get("package_versions"),
        "environment": current.get("environment"),
    }
    return preserved


def _generation_dependency_versions(
    package_versions: Mapping[str, Any],
) -> dict[str, str | None]:
    normalized = {str(name).lower(): value for name, value in package_versions.items()}
    return {
        dependency: (
            str(normalized[dependency]) if dependency in normalized else None
        )
        for dependency in GENERATION_DEPENDENCIES
    }


def _fingerprint_files(repository_root: Path, files: Sequence[Path]) -> str:
    unique_files = sorted(
        {path.resolve() for path in files if path.is_file()},
        key=lambda path: str(path),
    )
    if not unique_files:
        raise ValueError("No source files available for implementation fingerprinting.")

    digest = hashlib.sha256()
    for path in unique_files:
        try:
            name = path.relative_to(repository_root.resolve()).as_posix()
        except ValueError:
            name = path.name
        encoded_name = name.encode("utf-8")
        contents = path.read_bytes()
        digest.update(len(encoded_name).to_bytes(4, "big"))
        digest.update(encoded_name)
        digest.update(len(contents).to_bytes(8, "big"))
        digest.update(contents)
    return digest.hexdigest()


def _git_commit() -> str | None:
    result = _run_git("rev-parse", "HEAD")
    return result if result else None


def _git_dirty() -> bool | None:
    result = _run_git("status", "--porcelain", "--untracked-files=normal")
    return bool(result) if result is not None else None


def _run_git(*arguments: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *arguments],
            cwd=project_root(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def _callable_name(function: Callable[..., Any]) -> str:
    module = getattr(function, "__module__", type(function).__module__)
    name = getattr(function, "__qualname__", type(function).__qualname__)
    return f"{module}.{name}"


def _first_attribute(instance: Any, names: Sequence[str]) -> Any:
    for name in names:
        value = getattr(instance, name, None)
        if value is not None:
            return value
    return None


def _is_secret_key(key: str) -> bool:
    normalized = key.strip().lower().replace("-", "_")
    if normalized in _SECRET_KEYS or normalized.endswith("_password"):
        return True
    if normalized.endswith("_token") and not normalized.endswith("_tokens"):
        return True
    return any(part in normalized.split("_") for part in _SECRET_KEY_PARTS)


def _require_same(
    existing: Mapping[str, Any],
    current: Mapping[str, Any],
    key: str,
    description: str,
) -> None:
    if existing.get(key) != current.get(key):
        raise ValueError(
            f"Run manifest {description} mismatch; refusing to resume. "
            "Use a new run directory."
        )
