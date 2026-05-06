from __future__ import annotations

from dataclasses import dataclass
from typing import List, cast

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from .utils import compute_hdr, compute_hdr_size


@dataclass
class Normal:
    """Standard normal distribution wrapper."""

    loc: float = 0.0
    scale: float = 1.0
    y_min: float = -10.0
    y_max: float = 10.0

    def rvs(
        self, n: int, *, rng: np.random.Generator | None = None
    ) -> NDArray[np.float64]:
        """Generate random samples."""
        rng = rng or np.random.default_rng()
        return rng.normal(self.loc, self.scale, size=n)

    def pdf(self, y: np.ndarray | float) -> NDArray[np.float64]:
        """Compute PDF."""
        return cast(NDArray[np.float64], norm.pdf(y, loc=self.loc, scale=self.scale))

    def cdf(self, y: float | np.ndarray) -> NDArray[np.float64]:
        """Compute CDF."""
        return cast(NDArray[np.float64], norm.cdf(y, loc=self.loc, scale=self.scale))

    def get_hdr(self, alpha: float) -> List[List[float]]:
        """Get Highest Density Region."""
        return compute_hdr(self, self.y_min, self.y_max, alpha)

    def get_hdr_size(self, alpha: float) -> float:
        """Get size of HDR."""
        return compute_hdr_size(self, self.y_min, self.y_max, alpha)
