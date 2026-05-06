import numpy as np
from scipy.special import logsumexp
from sklearn.neighbors import KernelDensity  # type: ignore


def nearest_neighbours(
    calibration_point: float, frequency_dict: dict[float, int | float], k: int
) -> float:
    """Return k-th nearest distance from calibration_point to values in frequency_dict."""
    euclidean_distances = np.array([])

    for real_value, frequency in frequency_dict.items():
        euclidean_distances = np.append(
            euclidean_distances, [real_value] * int(frequency)
        )

    euclidean_distances = np.sqrt((euclidean_distances - calibration_point) ** 2)

    sorted_distances = np.sort(euclidean_distances, kind="quicksort")

    return float(sorted_distances[k - 1])


def euclidean_distance(
    calibration_point: float, frequency_dict: dict[float, int | float]
) -> float:
    """Return Euclidean distance between calibration_point and expected value of distribution."""

    total_count = sum(frequency_dict.values())
    expected_value = sum(
        value * (freq / total_count) for value, freq in frequency_dict.items()
    )

    return float(np.sqrt((expected_value - calibration_point) ** 2))


def kde(
    calibration_point: float,
    model_samples: dict[float, int | float],
    kernel: str = "gaussian",
) -> float:
    """Compute Kernel Density Estimation score."""
    values = np.array(list(model_samples.keys()))
    freqs = np.array(list(model_samples.values()), dtype=int)
    Y = np.repeat(values, freqs)[:, None]  # shape (N,1)

    calib = np.array([[calibration_point]])

    kde = KernelDensity(kernel=kernel, bandwidth="silverman")
    kde.fit(Y)

    log_dens_cal = kde.score_samples(calib)[0]
    return float(-np.exp(log_dens_cal))


def hdm(
    calibration_point: float,
    model_samples: dict[float, int | float],
    grid_range: tuple[float, float],
    kernel: str = "gaussian",
    hdr_granularity: int = 100,
) -> float:
    """Compute Highest Density Mass score."""
    values = np.array(list(model_samples.keys()))
    freqs = np.array(list(model_samples.values()), dtype=int)
    Y = np.repeat(values, freqs)[:, None]  # shape (N,1)

    calib = np.array([[calibration_point]])

    kde = KernelDensity(kernel=kernel, bandwidth="silverman")
    kde.fit(Y)

    y_min, y_max = grid_range
    grid = np.linspace(y_min, y_max, hdr_granularity)[:, None]

    log_dens_grid = kde.score_samples(grid)
    log_dens_cal = kde.score_samples(calib)[0]

    mask = log_dens_grid >= log_dens_cal
    log_mass = logsumexp(log_dens_grid[mask]) - logsumexp(log_dens_grid)
    return float(np.exp(log_mass))
