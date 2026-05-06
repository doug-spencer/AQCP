from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, cast

import numpy as np
from numpy.typing import NDArray

from .normal import Normal
from .utils import compute_hdr, compute_hdr_size


@dataclass
class Heteroscedastic:
    """Heteroscedastic normal distribution where mean and scale depend on x."""

    x_min: float
    x_max: float
    y_min: float = -10.0
    y_max: float = 10.0
    loc_a: float = 0.0
    loc_b: float = 0.0
    scale_a: float = 1.0
    scale_b: float = 0.0
    scale_min: float = 1e-6

    def _loc(self, x: np.ndarray | float) -> NDArray[np.float64]:
        result = self.loc_a * x + self.loc_b
        return np.asarray(result, dtype=np.float64)

    def _scale(self, x: np.ndarray | float) -> NDArray[np.float64]:
        s = self.scale_a * x + self.scale_b
        s = np.maximum(np.asarray(s, dtype=float), float(self.scale_min))
        return cast(NDArray[np.float64], s)

    def _distribution(self, x: float) -> Normal:
        """Return Normal distribution for given x."""
        mu = float(self._loc(x))
        sigma = float(self._scale(x))
        return Normal(loc=mu, scale=sigma, y_min=self.y_min, y_max=self.y_max)

    def rvs(
        self, n: int, *, rng: np.random.Generator | None = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate random samples."""
        rng = rng or np.random.default_rng()
        x = rng.uniform(self.x_min, self.x_max, size=n)
        mu = self._loc(x)
        sigma = self._scale(x)
        y = rng.normal(mu, sigma, size=n)
        return x, y

    def pdf_y_given_x(self, y: float | np.ndarray, x: float) -> NDArray[np.float64]:
        """Compute PDF of y given x."""
        return self._distribution(x).pdf(y)

    def cdf_y_given_x(self, y: float | np.ndarray, x: float) -> NDArray[np.float64]:
        """Compute CDF of y given x."""
        return self._distribution(x).cdf(y)

    def get_hdr(self, x: float, alpha: float) -> List[List[float]]:
        """Get Highest Density Region for y given x."""
        dist = self._distribution(x)
        return compute_hdr(dist, self.y_min, self.y_max, alpha)

    def get_hdr_size(self, x: float, alpha: float) -> float:
        """Get size of HDR for y given x."""
        dist = self._distribution(x)
        return compute_hdr_size(dist, self.y_min, self.y_max, alpha)
