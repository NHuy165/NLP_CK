from collections.abc import Mapping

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


class SeaHelmLoader(BenchmarkLoader):
    def load(
        self,
        limit: int | None,
        cache_dir: str | None,
        selection: BenchmarkSelection,
    ) -> list[BenchmarkSample]:
        if selection.split != "test":
            raise ValueError("SEA-HELM loaders currently use the Vietnamese vi split.")
        if selection.subset not in _DATASETS:
            raise ValueError(
                "SEA_HELM requires --benchmark-subset with one of: "
                + ", ".join(sorted(_DATASETS))
            )

        from datasets import load_dataset

        dataset = load_dataset(
            _DATASETS[selection.subset],
            "vi",
            split=selection.split,
            cache_dir=cache_dir,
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
            premise = first_text(row, "premise", "context")
            cause_or_effect = str(row.get("question", "")).strip().casefold()
            question = (
                "Theo tiền đề, nguyên nhân nào dẫn đến sự việc này?"
                if cause_or_effect == "cause"
                else "Theo tiền đề, sự việc nào có khả năng xảy ra tiếp theo?"
            )
            options = normalize_options(
                [row.get("choice1", ""), row.get("choice2", "")]
            )
            label = row.get("label", row.get("answer"))
            answer_key = self._zero_based_choice(label, options)
            return BenchmarkSample(
                sample_id=self._sample_id(row, index),
                question=question,
                context=premise,
                options=options,
                answer_key=answer_key,
            )

        question = first_text(row, "question", "query")
        context = flatten_context(
            row.get("passage", row.get("context", row.get("paragraph")))
        )

        if subset == "NLU_BELEBELE_MCQA":
            option_values = [
                row.get(f"answer{number}", row.get(f"option{number}", ""))
                for number in range(1, 5)
            ]
            options = normalize_options(option_values)
            label = row.get(
                "correct_answer_num",
                row.get("answer_key", row.get("label", row.get("answer"))),
            )
            answer_key = self._one_based_choice(label, options)
            return BenchmarkSample(
                sample_id=self._sample_id(row, index),
                question=question,
                context=context,
                options=options,
                answer_key=answer_key,
            )

        return BenchmarkSample(
            sample_id=self._sample_id(row, index),
            question=question,
            context=context,
            options={},
            answer_key=answer_text(row.get("answers", row.get("answer"))),
        )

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
        return text if text in options else None

    @staticmethod
    def _one_based_choice(value: object, options: dict[str, str]) -> str | None:
        if isinstance(value, int) or (
            isinstance(value, str) and value.strip().isdigit()
        ):
            index = int(value) - 1
            if 0 <= index < len(options):
                return sorted(options)[index]
        text = str(value).strip().upper() if value is not None else ""
        return text if text in options else None
