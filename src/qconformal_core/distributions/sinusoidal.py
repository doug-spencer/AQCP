from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from numpy.typing import NDArray

from qconformal_core.distributions import CombinedNormals
from .utils import compute_hdr, compute_hdr_size


@dataclass
class Sinusoidal:
    """Sinusoidal distribution where mean depends on x."""

    x_min: float = -10
    x_max: float = 10
    y_min: float = -1.5
    y_max: float = 1.5
    loc_amp: float = 0.5
    loc_freq: float = 0.8
    loc_offset: float = 0.05
    scale: float = 0.05
    scale_min: float = 1e-6

    def _component_mean(self, x: np.ndarray | float) -> NDArray[np.float64] | float:
        """Compute sinusoidal mean component for given x."""
        return self.loc_amp * np.sin(self.loc_freq * x) + self.loc_offset * x

    def _component_std(self, x: np.ndarray | float) -> NDArray[np.float64] | float:
        """Constant std for both components (could be made sinusoidal too)."""
        return np.full_like(x, np.maximum(self.scale, self.scale_min), dtype=float)

    def _distribution(self, x: float) -> CombinedNormals:
        """Return CombinedNormals for given x."""
        mean = float(self._component_mean(x))
        std = float(self._component_std(x))
        return CombinedNormals([-mean, mean], [std, std], [0.5, 0.5])

    def rvs(
        self, n: int, rng: np.random.Generator | None = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate random samples."""
        rng = rng or np.random.default_rng()
        xs = rng.uniform(self.x_min, self.x_max, size=n)
        ys = np.array([self._distribution(x).rvs(1)[0] for x in xs])
        return xs, ys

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
