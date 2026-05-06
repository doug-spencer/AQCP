from __future__ import annotations

import math
from typing import List, Tuple, Dict, Any

import numpy as np


def points_to_prediction_set(
    prediction_set: np.ndarray, min_val: float, max_val: float, n: int
) -> List[Tuple[float, float]]:
    """Takes points in an array that are those from a grid of n points that are in the prediction set and returns the prediction set as a list of tuples."""

    # Calculate the standard distance between points
    standard_distance = (max_val - min_val) / (n - 1)
    half_distance = standard_distance / 2  # Half the standard distance

    # Create an array of ranges
    ranges: List[Tuple[float, float]] = []
    if len(prediction_set) == 0:
        return ranges
    start = prediction_set[0]

    for i in range(1, len(prediction_set)):
        # Check if the current point is not contiguous with the previous point
        if (
            prediction_set[i] - prediction_set[i - 1] >= standard_distance * 1.5
        ):  # 1.5 for tolerance
            # Add the range adjusted by half the standard distance
            ranges.append(
                (start - half_distance, prediction_set[i - 1] + half_distance)
            )
            start = prediction_set[i]

    # Append the final range, also adjusted by half the standard distance
    ranges.append((start - half_distance, prediction_set[-1] + half_distance))

    return ranges


def create_log_spaced_points(dictionary: Dict[str, Any]) -> List[int]:
    """
    Create logarithmically spaced points from a Dict with 'start', 'end', and 'resolution' keys.
    """
    start = dictionary["start"]
    end = dictionary["end"]
    resolution = dictionary["resolution"]
    ratio = (end / start) ** (1 / (resolution - 1))
    return [math.ceil(start * (ratio**i)) for i in range(resolution)]
