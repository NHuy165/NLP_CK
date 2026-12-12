from src.outbound_adapters.models.huggingface_causal_lm_base import (
    HuggingFaceCausalLMBase,
)


def resolve_single_token_id(model: HuggingFaceCausalLMBase, token_text: str) -> int:
    token_ids = model.encode_plain_tokens(token_text)
    assert len(token_ids) == 1, (
        f"Expected single token for {token_text!r}, got {token_ids}"
    )
    return token_ids[0]


def encode_optional_text(model: HuggingFaceCausalLMBase, text: str) -> list[int]:
    if not text:
        return []
    return model.encode_plain_tokens(text)
