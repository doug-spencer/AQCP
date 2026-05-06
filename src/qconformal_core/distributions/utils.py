from __future__ import annotations

from typing import Any, List

import numpy as np


def ranges_from_mask(y: np.ndarray, mask: np.ndarray) -> List[List[float]]:
    """Convert a boolean mask over sorted y into disjoint [start, end] ranges."""
    y = np.asarray(y)
    mask = np.asarray(mask, dtype=bool)
    if y.ndim != 1 or mask.ndim != 1 or y.size != mask.size:
        raise ValueError("y and mask must be 1D arrays of the same length")
    if y.size == 0:
        return []
    # Find run boundaries
    diff = np.diff(mask.astype(int), prepend=0, append=0)
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0] - 1
    ranges = []
    for s, e in zip(starts, ends):
        ranges.append([float(y[s]), float(y[e])])
    return ranges


def hdr_mask_from_pdf(pdf_vals: np.ndarray, dy: float, mass: float) -> float:
    """Return the density threshold tau s.t. integral(pdf >= tau) ~= mass."""
    if not (0.0 < mass < 1.0):
        raise ValueError("mass must be in (0,1)")
    v = np.asarray(pdf_vals, dtype=float).ravel()
    if v.size == 0:
        raise ValueError("empty pdf_vals")
    order = np.argsort(v)[::-1]
    v_sorted = v[order]
    sum = np.cumsum(v_sorted) * dy
    # Find first index where cumulative mass reaches/exceeds target
    idx = np.searchsorted(sum, mass, side="left")
    idx = min(np.int_(idx), np.int_(v_sorted.size - 1))
    tau = v_sorted[idx]
    return float(tau)


def compute_hdr(
    dist: Any, y_min: float, y_max: float, alpha: float, grid_size: int = 2000
) -> List[List[float]]:
    """Compute Highest Density Region (HDR) for a distribution, returning a list of (start, end) tuples."""
    y = np.linspace(y_min, y_max, grid_size)
    dy = y[1] - y[0]
    pdf = dist.pdf(y)

    # Target mass is 1 - alpha
    mass = 1.0 - alpha
    # Clamp mass to (0, 1) to avoid numerical issues
    mass = max(1e-6, min(1.0 - 1e-6, mass))

    tau = hdr_mask_from_pdf(pdf, dy, mass)
    mask = pdf >= tau
    return ranges_from_mask(y, mask)


def compute_hdr_size(
    dist: Any, y_min: float, y_max: float, alpha: float, grid_size: int = 2000
) -> float:
    """Compute the total size (length) of the HDR."""
    hdr = compute_hdr(dist, y_min, y_max, alpha, grid_size)
    return sum(end - start for start, end in hdr)
