from dataclasses import dataclass


@dataclass
class GenerationInput:
    prompt: str
    max_steps: int  # Thường là 32768
