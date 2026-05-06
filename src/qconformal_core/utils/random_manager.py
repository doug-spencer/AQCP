import random

import numpy as np
import torch


class RandomManager:
    """Manages random seeds for reproducibility."""

    def __init__(self, seed: int | None = None):
        if seed is not None:
            random.seed(seed)
            torch.manual_seed(seed)
            self.np_rng = np.random.default_rng(seed)
            self.torch_gen = torch.Generator().manual_seed(seed)
        else:
            random.seed()
            torch.seed()
            self.np_rng = np.random.default_rng()
            self.torch_gen = torch.Generator()


rm = RandomManager(seed=55)
