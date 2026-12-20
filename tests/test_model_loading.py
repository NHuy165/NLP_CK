import json
import unittest
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from src.data_payload.torch_data_payload import TorchDataPayload
from src.outbound_adapters.models.deepseek_r1_distill_qwen_1_5b_model import (
    DeepSeekR1DistillQwen1_5BModel,
)
from src.outbound_adapters.models.revisions import DEFAULT_MODEL_REVISIONS
from src.pipeline.config.modules.enums import ModelName, QuantizationMode
from src.pipeline.config.modules.model_config import ModelConfig
from src.pipeline.factories.model_factory import build_model


class _FakeCausalLM(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = torch.nn.Embedding(8, 4)
        self.generation_config = SimpleNamespace(eos_token_id=1)
        self.received_cache: DynamicCache | None = None

    def get_input_embeddings(self) -> torch.nn.Embedding:
        return self.embedding

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        past_key_values: DynamicCache,
        use_cache: bool,
    ) -> SimpleNamespace:
        assert use_cache
        self.received_cache = past_key_values
        logits = torch.zeros(
            (1, inputs_embeds.shape[1], 8),
            device=inputs_embeds.device,
        )
        logits[0, -1, 2] = 3.0
        return SimpleNamespace(logits=logits, past_key_values=past_key_values)


def _tokenizer() -> MagicMock:
    tokenizer = MagicMock()
    tokenizer.eos_token_id = 1
    tokenizer.chat_template = "fake-chat-template"
    return tokenizer


def _load_1_5b(**overrides: object) -> tuple[DeepSeekR1DistillQwen1_5BModel, MagicMock, MagicMock]:
    kwargs = {
        "torch_dtype": torch.float16,
        "device_map": "auto",
        "load_in_8bit": False,
        "load_in_4bit": False,
        "cache_dir": None,
    }
    kwargs.update(overrides)
    with (
        patch.object(AutoTokenizer, "from_pretrained", return_value=_tokenizer()) as tokenizer_load,
        patch.object(AutoModelForCausalLM, "from_pretrained", return_value=_FakeCausalLM()) as model_load,
    ):
        model = DeepSeekR1DistillQwen1_5BModel(**kwargs)
    return model, tokenizer_load, model_load


class ModelRevisionTests(unittest.TestCase):
    def test_default_revision_is_resolved_and_serialized_per_model(self) -> None:
        for model_name, expected_revision in DEFAULT_MODEL_REVISIONS.items():
            with self.subTest(model=model_name):
                config = ModelConfig(model_name=model_name)
                self.assertEqual(config.model_revision, expected_revision)
                self.assertRegex(config.model_revision, r"^[0-9a-f]{40}$")
                serialized = json.loads(json.dumps(asdict(config)))
                self.assertEqual(serialized["model_revision"], expected_revision)

    def test_explicit_revision_must_be_an_immutable_commit_sha(self) -> None:
        replacement = "a" * 40
        config = ModelConfig(
            model_name=ModelName.DEEPSEEK_R1_DISTILL_QWEN_1_5B,
            model_revision=replacement,
        )
        self.assertEqual(config.model_revision, replacement)
        for invalid in (None, "main", "v1.0", "A" * 40, "abc"):
            if invalid is None:
                continue
            with self.subTest(revision=invalid), self.assertRaises(ValueError):
                ModelConfig(
                    model_name=ModelName.DEEPSEEK_R1_DISTILL_QWEN_1_5B,
                    model_revision=invalid,
                )

    def test_config_uses_kaggle_safe_dtype_defaults_and_validates_dtypes(self) -> None:
        config = ModelConfig(model_name=ModelName.DEEPSEEK_R1_DISTILL_QWEN_7B)
        self.assertEqual(config.model_dtype, "float16")
        self.assertEqual(config.prob_dtype, "float32")
        self.assertEqual(config.device_map, "auto")
        with self.assertRaises(ValueError):
            ModelConfig(
                model_name=ModelName.DEEPSEEK_R1_DISTILL_QWEN_7B,
                model_dtype="float64",
            )
        with self.assertRaises(ValueError):
            ModelConfig(
                model_name=ModelName.DEEPSEEK_R1_DISTILL_QWEN_7B,
                prob_dtype="float64",
            )


class HuggingFaceLoaderTests(unittest.TestCase):
    def test_model_and_tokenizer_share_revision_and_auto_sharding_options(self) -> None:
        max_memory = {0: "14GiB", 1: "14GiB"}
        model, tokenizer_load, model_load = _load_1_5b(max_memory=max_memory)

        expected_revision = DeepSeekR1DistillQwen1_5BModel.MODEL_REVISION
        self.assertEqual(model.model_revision, expected_revision)
        tokenizer_kwargs = tokenizer_load.call_args.kwargs
        model_kwargs = model_load.call_args.kwargs
        self.assertEqual(tokenizer_kwargs["revision"], expected_revision)
        self.assertEqual(model_kwargs["revision"], expected_revision)
        self.assertEqual(model_kwargs["dtype"], torch.float16)
        self.assertEqual(model_kwargs["device_map"], "auto")
        self.assertEqual(model_kwargs["max_memory"], max_memory)
        self.assertFalse(model_kwargs["use_kernels"])

    def test_default_direct_load_uses_the_concrete_model_revision(self) -> None:
        _, tokenizer_load, model_load = _load_1_5b()
        expected_revision = DeepSeekR1DistillQwen1_5BModel.MODEL_REVISION
        self.assertEqual(tokenizer_load.call_args.kwargs["revision"], expected_revision)
        self.assertEqual(model_load.call_args.kwargs["revision"], expected_revision)
        self.assertIsNone(model_load.call_args.kwargs["max_memory"])

    def test_int4_uses_selected_compute_dtype(self) -> None:
        with patch(
            "src.outbound_adapters.models.huggingface_causal_lm_base.BitsAndBytesConfig",
            side_effect=lambda **kwargs: SimpleNamespace(**kwargs),
        ) as quantization_constructor:
            _, _, model_load = _load_1_5b(
                torch_dtype=torch.float16,
                load_in_4bit=True,
            )
        quantization_constructor.assert_called_once_with(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        quantization_config = model_load.call_args.kwargs["quantization_config"]
        self.assertTrue(quantization_config.load_in_4bit)
        self.assertEqual(quantization_config.bnb_4bit_compute_dtype, torch.float16)

    def test_invalid_quantization_dtype_revision_and_memory_raise_value_error(self) -> None:
        invalid_cases = (
            {"load_in_8bit": True, "load_in_4bit": True},
            {"torch_dtype": torch.float64},
            {"model_revision": "main"},
            {"max_memory": {}},
        )
        for overrides in invalid_cases:
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                _load_1_5b(**overrides)

    def test_forward_still_uses_dynamic_cache(self) -> None:
        model, _, _ = _load_1_5b()
        embeds = TorchDataPayload(data=torch.ones((1, 2, 4)))
        logits, cache_payload = model.forward_embeds(embeds)
        self.assertEqual(logits.as_tensor().shape, (8,))
        self.assertIsInstance(cache_payload.as_cache(), DynamicCache)
        first_cache = cache_payload.as_cache()

        _, second_cache_payload = model.forward_embeds(
            embeds,
            past_context=cache_payload,
        )
        self.assertIs(second_cache_payload.as_cache(), first_cache)
        self.assertIs(model.model.received_cache, first_cache)


class ModelFactoryTests(unittest.TestCase):
    def test_factory_forwards_revision_quantization_and_optional_memory(self) -> None:
        config = ModelConfig(
            model_name=ModelName.DEEPSEEK_R1_DISTILL_QWEN_7B,
            model_dtype="bfloat16",
            quantization=QuantizationMode.INT4,
        )
        expected = object()
        with patch(
            "src.pipeline.factories.model_factory.DeepSeekR1DistillQwen7BModel",
            return_value=expected,
        ) as constructor:
            actual = build_model(
                config=config,
                cache_dir="cache",
                max_memory={0: "14GiB", 1: "14GiB"},
            )
        self.assertIs(actual, expected)
        constructor.assert_called_once_with(
            torch_dtype=torch.bfloat16,
            device_map="auto",
            load_in_8bit=False,
            load_in_4bit=True,
            cache_dir="cache",
            model_revision=DEFAULT_MODEL_REVISIONS[
                ModelName.DEEPSEEK_R1_DISTILL_QWEN_7B
            ],
            max_memory={0: "14GiB", 1: "14GiB"},
        )


if __name__ == "__main__":
    unittest.main()
