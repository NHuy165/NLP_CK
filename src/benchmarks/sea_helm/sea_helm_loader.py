from collections.abc import Mapping, Sequence

from src.benchmarks.core.benchmark_loader import (
    BenchmarkLoader,
    BenchmarkSelection,
)
from src.benchmarks.core.benchmark_sample import BenchmarkSample
from src.benchmarks.core.row_utils import (
    answer_text,
    first_text,
    flatten_context,
    normalize_options,
)

_DATASETS = {
    "NLR_CAUSAL_REASONING": "aisingapore/NLR-Causal-Reasoning",
    "NLU_BELEBELE_MCQA": "aisingapore/NLU-Belebele-MCQA",
    "NLU_QUESTION_ANSWERING": "aisingapore/NLU-Question-Answering",
}
# Resolved from each public Hugging Face dataset API (gated: auto).
_DATASET_REVISIONS = {
    "NLR_CAUSAL_REASONING": "24ec54e10ab51972b545c0caf336099a85e3a6b3",
    "NLU_BELEBELE_MCQA": "b34c4cecaa391f163837d5b0499b8185bc4ef9a6",
    "NLU_QUESTION_ANSWERING": "93c21c404ac2525fb9ff904093fe83a9450ee74f",
}


class SeaHelmLoader(BenchmarkLoader):
    dataset_revisions = _DATASET_REVISIONS
    dataset_revision = "subset-specific"
    def load(
        self,
        limit: int | None,
        cache_dir: str | None,
        selection: BenchmarkSelection,
    ) -> list[BenchmarkSample]:
        if selection.split != "test":
            raise ValueError(
                "SEA-HELM uses the Hugging Face config 'vi' and split 'eval'; "
                "pass --benchmark-split test."
            )
        if selection.subset not in _DATASETS:
            raise ValueError(
                "SEA_HELM requires --benchmark-subset with one of: "
                + ", ".join(sorted(_DATASETS))
            )

        from datasets import load_dataset

        self.dataset_id = _DATASETS[selection.subset]
        self.dataset_revision = _DATASET_REVISIONS[selection.subset]
        dataset = load_dataset(
            self.dataset_id,
            "vi",
            split="eval",
            cache_dir=cache_dir,
            revision=self.dataset_revision,
        )
        samples: list[BenchmarkSample] = []
        for index, row in enumerate(dataset):
            if not isinstance(row, Mapping):
                raise ValueError(f"SEA-HELM row {index} must be a mapping.")
            samples.append(self._to_sample(row, selection.subset, index))
            if limit is not None and len(samples) >= limit:
                break
        return samples

    def _to_sample(
        self,
        row: Mapping[str, object],
        subset: str,
        index: int,
    ) -> BenchmarkSample:
        if subset == "NLR_CAUSAL_REASONING":
            prompts = self._nested_mapping(row.get("prompts"), "prompts")
            premise = first_text(prompts, "premise", "context")
            translated_question = prompts.get("question_translated")
            if isinstance(translated_question, str) and translated_question.strip():
                question = translated_question.strip()
            else:
                metadata = row.get("metadata")
                question_type = (
                    metadata.get("question")
                    if isinstance(metadata, Mapping)
                    else row.get("question")
                )
                cause_or_effect = (
                    str(question_type).strip().casefold()
                    if question_type is not None
                    else ""
                )
                if cause_or_effect == "cause":
                    question = "Theo tiền đề, nguyên nhân nào dẫn đến sự việc này?"
                elif cause_or_effect == "effect":
                    question = "Theo tiền đề, sự việc nào có khả năng xảy ra tiếp theo?"
                else:
                    raise ValueError(
                        "SEA-HELM NLR causal row has an unsupported question type: "
                        f"{question_type!r}"
                    )

            options = normalize_options(
                [prompts.get("choice1", ""), prompts.get("choice2", "")]
            )
            label = row.get("label", row.get("answer"))
            answer_key = self._zero_based_choice(label, options)
            if label is not None and answer_key is None:
                raise ValueError(
                    f"SEA-HELM NLR causal row has an unsupported label: {label!r}"
                )
            return BenchmarkSample(
                sample_id=self._sample_id(row, index),
                question=question,
                context=premise,
                options=options,
                answer_key=answer_key,
            )

        if subset == "NLU_BELEBELE_MCQA":
            prompts = self._row_prompts(row)
            question = first_text(prompts, "question", "query")
            context = flatten_context(
                prompts.get(
                    "text",
                    prompts.get("passage", row.get("context", row.get("paragraph"))),
                )
            )
            option_values = [
                prompts.get(
                    f"choice{number}",
                    row.get(f"answer{number}", row.get(f"option{number}", "")),
                )
                for number in range(1, 5)
            ]
            options = normalize_options(option_values)
            label = row.get(
                "correct_answer_num",
                row.get("answer_key", row.get("label", row.get("answer"))),
            )
            answer_key = self._one_based_choice(label, options)
            if label is not None and answer_key is None:
                raise ValueError(
                    "SEA-HELM Belebele row has an unsupported label: "
                    f"{label!r}"
                )
            return BenchmarkSample(
                sample_id=self._sample_id(row, index),
                question=question,
                context=context,
                options=options,
                answer_key=answer_key,
            )

        prompts = self._row_prompts(row)
        question = first_text(prompts, "question", "query")
        context = flatten_context(
            prompts.get(
                "text",
                row.get("passage", row.get("context", row.get("paragraph"))),
            )
        )
        return BenchmarkSample(
            sample_id=self._sample_id(row, index),
            question=question,
            context=context,
            options={},
            answer_key=answer_text(
                row.get("label", row.get("answers", row.get("answer")))
            ),
        )

    def _row_prompts(self, row: Mapping[str, object]) -> Mapping[str, object]:
        if "prompts" in row:
            return self._nested_mapping(row.get("prompts"), "prompts")
        return row

    @staticmethod
    def _nested_mapping(value: object, field_name: str) -> Mapping[str, object]:
        if isinstance(value, Mapping):
            fields = dict(value)
        elif (
            isinstance(value, Sequence)
            and not isinstance(value, (str, bytes))
            and value
            and isinstance(value[0], Mapping)
        ):
            fields = dict(value[0])
        else:
            raise ValueError(
                f"SEA-HELM row field {field_name!r} must contain a mapping."
            )

        for key, item in fields.items():
            if isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
                if not item:
                    raise ValueError(f"SEA-HELM {field_name}.{key} must not be empty.")
                fields[key] = item[0]
        return fields

    @staticmethod
    def _sample_id(row: Mapping[str, object], index: int) -> str:
        return str(row.get("id", row.get("idx", index)))

    @staticmethod
    def _zero_based_choice(value: object, options: dict[str, str]) -> str | None:
        if isinstance(value, int) or (
            isinstance(value, str) and value.strip().isdigit()
        ):
            index = int(value)
            if 0 <= index < len(options):
                return sorted(options)[index]
        text = str(value).strip().upper() if value is not None else ""
        if text in options:
            return text
        choice_aliases = {"CHOICE1": "A", "CHOICE2": "B"}
        if text in choice_aliases and choice_aliases[text] in options:
            return choice_aliases[text]
        for key, option in options.items():
            if text == option.strip().upper():
                return key
        return None
        return None

    @staticmethod
    def _one_based_choice(value: object, options: dict[str, str]) -> str | None:
        if isinstance(value, int) or (
            isinstance(value, str) and value.strip().isdigit()
        ):
            index = int(value) - 1
            if 0 <= index < len(options):
                return sorted(options)[index]
        text = str(value).strip().upper() if value is not None else ""
        if text in options:
            return text
        if text.startswith("CHOICE") and text[6:].isdigit():
            index = int(text[6:]) - 1
            keys = sorted(options)
            if 0 <= index < len(keys):
                return keys[index]
        for key, option in options.items():
            if text == option.strip().upper():
                return key
        return None
