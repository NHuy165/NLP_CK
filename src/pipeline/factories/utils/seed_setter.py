import random

import torch


def set_random_seed(seed: int) -> None:
    assert seed >= 0
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
