from src.benchmarks.core.benchmark_sample import BenchmarkSample


def format_multiple_choice_prompt(sample: BenchmarkSample) -> str:
    sorted_keys = sorted(sample.options.keys())
    assert len(sorted_keys) >= 2

    formatted_options = "\n".join(
        f"{key}. {sample.options[key]}" for key in sorted_keys
    )
    choices_label = ", ".join(sorted_keys[:-1]) + f", or {sorted_keys[-1]}"

    context = f"Context:\n{sample.context}\n\n" if sample.context else ""
    return (
        f"{context}Question:\n{sample.question}\n\n"
        f"Options:\n{formatted_options}\n\n"
        f"Reason step by step, then conclude with ONLY the final option letter "
        f"({choices_label}) inside \\boxed{{}}, for example \\boxed{{{sorted_keys[0]}}}."
    )


def format_short_answer_prompt(sample: BenchmarkSample) -> str:
    context = f"Context:\n{sample.context}\n\n" if sample.context else ""
    return (
        f"{context}Question:\n{sample.question}\n\n"
        "Answer the question using the context when provided. Reason step by step, "
        "then conclude with only the concise final answer inside \\boxed{}."
    )


def format_benchmark_prompt(sample: BenchmarkSample) -> str:
    if sample.options:
        return format_multiple_choice_prompt(sample)
    return format_short_answer_prompt(sample)
