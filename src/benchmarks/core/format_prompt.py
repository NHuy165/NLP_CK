from src.benchmarks.core.benchmark_sample import BenchmarkSample


def format_prompt(sample: BenchmarkSample) -> str:
    formatted_options = "\n".join(
        f"{key}. {value}" for key, value in sorted(sample.options.items())
    )
    prompt = (
        f"Question:\n{sample.question}\n\n"
        f"Options:\n{formatted_options}\n\n"
        f"Reason step by step and put ONLY the final option letter (A, B, C, or D) inside \\boxed{{}}."
    )
    return prompt
