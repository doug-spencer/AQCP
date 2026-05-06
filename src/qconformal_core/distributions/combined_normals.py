from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
from scipy.stats import norm

from .utils import compute_hdr, compute_hdr_size


@dataclass
class CombinedNormals:
    """Weighted sum of normal distributions."""

    means: Sequence[float]
    scales: Sequence[float]
    weights: Sequence[float]
    y_min: float = -10.0
    y_max: float = 10.0

    def __post_init__(self) -> None:
        m, s, w = map(len, (self.means, self.scales, self.weights))
        if not (m == s == w and m > 0):
            raise ValueError("means, scales, weights must be same length > 0")
        weights = np.asarray(self.weights, dtype=float)
        if np.any(weights < 0):
            raise ValueError("weights must be non-negative")
        total = weights.sum()
        if total <= 0:
            raise ValueError("weights must sum to > 0")
        self.weights = (weights / total).tolist()

    def rvs(self, n: int, *, rng: np.random.Generator | None = None) -> np.ndarray:
        """Generate random samples."""
        rng = rng or np.random.default_rng()
        comp_idx = rng.choice(len(self.weights), size=n, p=np.asarray(self.weights))
        y = np.empty(n, dtype=float)
        means = np.asarray(self.means, dtype=float)
        scales = np.asarray(self.scales, dtype=float)
        for k in range(len(self.weights)):
            mask = comp_idx == k
            cnt = int(mask.sum())
            if cnt:
                y[mask] = rng.normal(means[k], scales[k], size=cnt)
        return y

    def pdf(self, y: float | np.ndarray) -> np.ndarray:
        """Compute PDF."""
        y = np.asarray(y, dtype=float)
        pdf = np.zeros_like(y, dtype=float)
        for w, mu, sigma in zip(self.weights, self.means, self.scales):
            pdf += w * norm.pdf(y, loc=mu, scale=sigma)
        return pdf

    def cdf(self, y: float | np.ndarray) -> np.ndarray:
        """Compute CDF."""
        y = np.asarray(y, dtype=float)
        cdf = np.zeros_like(y, dtype=float)
        for w, mu, sigma in zip(self.weights, self.means, self.scales):
            cdf += w * norm.cdf(y, loc=mu, scale=sigma)
        return cdf

    def get_hdr(self, alpha: float) -> List[List[float]]:
        """Get Highest Density Region."""
        return compute_hdr(self, self.y_min, self.y_max, alpha)

    def get_hdr_size(self, alpha: float) -> float:
        """Get size of HDR."""
        return compute_hdr_size(self, self.y_min, self.y_max, alpha)
