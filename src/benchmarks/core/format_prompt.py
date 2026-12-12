from src.benchmarks.core.benchmark_sample import BenchmarkSample


def format_multiple_choice_prompt(sample: BenchmarkSample) -> str:
    sorted_keys = sorted(sample.options.keys())
    assert len(sorted_keys) >= 2

    formatted_options = "\n".join(
        f"{key}. {sample.options[key]}" for key in sorted_keys
    )
    choices_label = ", ".join(sorted_keys[:-1]) + f", or {sorted_keys[-1]}"

    return (
        f"Question:\n{sample.question}\n\n"
        f"Options:\n{formatted_options}\n\n"
        f"Reason step by step, then conclude with ONLY the final option letter "
        f"({choices_label}) inside \\boxed{{}}, for example \\boxed{{{sorted_keys[0]}}}."
    )
