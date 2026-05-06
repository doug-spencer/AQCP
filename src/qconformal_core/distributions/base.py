from __future__ import annotations

from typing import Any, List, Protocol, Tuple

import numpy as np

ArrayLike = Any


class UnconditionalDist(Protocol):
    """Protocol for unconditional distributions."""

    def rvs(self, n: int, *, rng: np.random.Generator | None = None) -> np.ndarray:
        """Sample n random values."""
        ...

    def pdf(self, y: ArrayLike) -> np.ndarray:
        """Probability density function."""
        ...

    def cdf(self, y: ArrayLike) -> np.ndarray:
        """Cumulative distribution function."""
        ...

    def get_hdr(self, alpha: float) -> List[List[float]]:
        """Get Highest Density Region for a given alpha."""
        ...

    def get_hdr_size(self, alpha: float) -> float:
        """Get the total size of the HDR."""
        ...


class ConditionalDist(Protocol):
    """Protocol for conditional distributions."""

    def rvs(
        self, n: int, *, rng: np.random.Generator | None = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Sample n (x, y) pairs."""
        ...

    def pdf_y_given_x(self, y: ArrayLike, x: ArrayLike) -> np.ndarray:
        """PDF of y given x."""
        ...

    def cdf_y_given_x(self, y: ArrayLike, x: ArrayLike) -> np.ndarray:
        """CDF of y given x."""
        ...

    def get_hdr(self, x: float, alpha: float) -> List[List[float]]:
        """Get HDR for y given x and alpha."""
        ...

    def get_hdr_size(self, x: float, alpha: float) -> float:
        """Get size of HDR for y given x and alpha."""
        ...
