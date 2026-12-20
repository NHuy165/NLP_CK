from dataclasses import dataclass


@dataclass(frozen=True)
class SeLaRPolicyConfig:
    entropy_threshold: float = 0.5
    selar_topk: int = 3
    generation_temperature: float = 0.6
    generation_top_k: int = 20
    generation_top_p: float = 0.95
    generation_min_p: float = 0.0
    selar_think_end_control: bool = False

    def __post_init__(self) -> None:
        if not 0.0 <= self.entropy_threshold <= 1.0:
            raise ValueError("SeLaR entropy_threshold must be in [0, 1].")
        if self.selar_topk < 2:
            raise ValueError("selar_topk must be at least 2.")
        if self.generation_temperature <= 0.0:
            raise ValueError("SeLaR generation_temperature must be positive.")
        if self.generation_top_k < 1:
            raise ValueError("SeLaR generation_top_k must be at least 1.")
        if not 0.0 < self.generation_top_p <= 1.0:
            raise ValueError("SeLaR generation_top_p must be in (0, 1].")
        if not 0.0 <= self.generation_min_p <= 1.0:
            raise ValueError("SeLaR generation_min_p must be in [0, 1].")
