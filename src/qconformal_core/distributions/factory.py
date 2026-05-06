from __future__ import annotations

from typing import Any, Dict

from .base import ConditionalDist, UnconditionalDist
from .combined_normals import CombinedNormals
from .heteroscedastic import Heteroscedastic
from .normal import Normal
from .sinusoidal import Sinusoidal
from .skewed_normal import SkewedNormal


def create_distribution(config: Dict[str, Any]) -> UnconditionalDist | ConditionalDist:
    """Create a distribution instance from configuration."""
    dist = (config.get("distribution", "")).lower()
    y_min = float(config.get("y_min", -10.0))
    y_max = float(config.get("y_max", 10.0))

    if dist == "standard_normal":
        return Normal(
            loc=float(config.get("loc", 0.0)),
            scale=float(config.get("scale", 1.0)),
            y_min=y_min,
            y_max=y_max,
        )

    elif dist == "skewed_normal":
        return SkewedNormal(
            loc=float(config.get("loc", 0.0)),
            scale=float(config.get("scale", 1.0)),
            skew=float(config.get("skew", 0.0)),
            y_min=y_min,
            y_max=y_max,
        )

    elif dist == "combined_normals":
        return CombinedNormals(
            means=[float(m) for m in config.get("means", [-0.75, 0.75])],
            scales=[float(s) for s in config.get("scales", [0.1, 0.1])],
            weights=[float(w) for w in config.get("weights", [0.5, 0.5])],
            y_min=y_min,
            y_max=y_max,
        )

    elif dist == "heteroscedastic":
        return Heteroscedastic(
            x_min=float(config.get("x_min", -10)),
            x_max=float(config.get("x_max", 10)),
            y_min=y_min,
            y_max=y_max,
            loc_a=float(config.get("loc_a", 0.0)),
            loc_b=float(config.get("loc_b", 0.0)),
            scale_a=float(config.get("scale_a", 1.0)),
            scale_b=float(config.get("scale_b", 0.0)),
            scale_min=float(config.get("scale_min", 1e-6)),
        )

    elif dist == "sinusoidal":
        return Sinusoidal(
            x_min=float(config.get("x_min", -10)),
            x_max=float(config.get("x_max", 10)),
            y_min=y_min,
            y_max=y_max,
            loc_amp=float(config.get("loc_amp", 0.5)),
            loc_freq=float(config.get("loc_freq", 0.8)),
            loc_offset=float(config.get("loc_offset", 0.05)),
            scale=float(config.get("scale_amp", 0.5)),
            scale_min=float(config.get("scale_min", 1e-6)),
        )

    else:
        raise ValueError(f"Unsupported conditional distribution: {dist!r}")
