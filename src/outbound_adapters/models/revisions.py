import re

from src.pipeline.config.modules.enums import ModelName

# Full commit SHAs returned by https://huggingface.co/api/models/<model-id>.
# Keeping model weights and tokenizer files on the same immutable revision makes
# benchmark runs reproducible even when the Hub's main branch changes.
MODEL_REVISIONS: dict[str, str] = {
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B": (
        "ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562"
    ),
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B": (
        "916b56a44061fd5cd7d6a8fb632557ed4f724f60"
    ),
}

DEFAULT_MODEL_REVISIONS: dict[ModelName, str] = {
    ModelName.DEEPSEEK_R1_DISTILL_QWEN_1_5B: MODEL_REVISIONS[
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    ],
    ModelName.DEEPSEEK_R1_DISTILL_QWEN_7B: MODEL_REVISIONS[
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
    ],
}

_COMMIT_SHA_PATTERN = re.compile(r"[0-9a-f]{40}")


def validate_model_revision(revision: str) -> str:
    if not isinstance(revision, str) or _COMMIT_SHA_PATTERN.fullmatch(revision) is None:
        raise ValueError(
            "model_revision must be a full 40-character lowercase Git commit SHA, "
            f"got {revision!r}."
        )
    return revision


def resolve_model_revision(
    model_name: ModelName,
    revision: str | None = None,
) -> str:
    if revision is not None:
        return validate_model_revision(revision)
    try:
        return DEFAULT_MODEL_REVISIONS[model_name]
    except KeyError as exc:
        raise ValueError(f"No default model revision for model: {model_name!r}") from exc
