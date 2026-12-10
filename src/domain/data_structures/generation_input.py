from dataclasses import dataclass


@dataclass
class GenerationInput:
    prompt: str
    max_steps: int  # Thường là 32768
    temperature: float
    max_candidate_tokens: int
    cumulative_prob_threshold: float
