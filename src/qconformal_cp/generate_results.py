from __future__ import annotations

import numpy as np
import pandas as pd

from qconformal_core.utils.file_handling import load_yaml, save_config_in_figure_folder

from .cp_algorithm import CPAlgorithm
from .generate_figures import _normalize_results_path


def set_size_against_M(results_config_path: str, figure_id: str) -> None:
    """Evaluate conformal prediction algorithms across different shot counts (M values)."""
    results_config = load_yaml(f"configs/results/{results_config_path}")
    M_list = results_config["common_properties"]["M_list"]
    df = pd.DataFrame({"M": M_list})

    for algo_config in results_config["algorithm_profiles"]:

        set_size_avg = np.zeros_like(M_list, dtype=float)
        coverage_avg = np.zeros_like(M_list, dtype=float)

        for i, M in enumerate(M_list):
            algo_config = results_config["common_properties"] | algo_config
            algo_config["M"] = M
            print(f"generating results for: {algo_config}")
            cp = CPAlgorithm(algo_config)

            cp.split_data(None)
            coverage_data, set_size_data = cp.validate_online(update_cal_data=True)

            coverage_avg[i] = np.mean(coverage_data)
            set_size_avg[i] = np.mean(set_size_data)

        algo_name = algo_config["name"]
        df[f"{algo_name} set size average"] = set_size_avg
        df[f"{algo_name} coverage average"] = coverage_avg

        results_path = _normalize_results_path(figure_id)
        results_path.mkdir(parents=True, exist_ok=True)
        df.to_csv(results_path / "results.csv", index=False)
    save_config_in_figure_folder(figure_id, results_config_path)


def coverage_against_time(results_config_path: str, figure_id: str) -> None:
    """Evaluate conformal prediction coverage over time."""
    results_config = load_yaml(f"configs/results/{results_config_path}")
    common = results_config["common_properties"]

    df = pd.DataFrame({"time": range(9900)})
    for algo_config in results_config["algorithm_profiles"]:
        algo_config = results_config["common_properties"] | algo_config
        print(f"generating results for: {algo_config}")
        cp = CPAlgorithm(algo_config)
        cp.split_data(None)
        coverage_data, set_size_data = cp.validate_online(common["update_cal_data"])

        algo_name = algo_config["name"]
        df[f"{algo_name} coverage data"] = coverage_data
        df[f"{algo_name} set size data"] = set_size_data

    results_path = _normalize_results_path(figure_id)
    results_path.mkdir(parents=True, exist_ok=True)
    df.to_csv(results_path / "results.csv", index=False)
    save_config_in_figure_folder(figure_id, results_config_path)


def prediction_points(results_config_path: str, figure_id: str) -> None:
    """Generate prediction points for a specific job."""
    import pickle

    results_config = load_yaml(f"configs/results/{results_config_path}")
    hardware = results_config["alg"]["hardware"]
    score_function = results_config["alg"]["score_function"]
    alpha_str = str(results_config["alg"]["alpha"])[2:]
    job_number = results_config["job_number"]
    cp = CPAlgorithm(results_config["alg"])
    cp.split_data([job_number])
    cp.calibrate()
    prediction_points_result = cp.generate_prediction_points()

    results_path = _normalize_results_path(figure_id)
    results_path.mkdir(parents=True, exist_ok=True)

    with open(
        results_path
        / f"results_{hardware}_{job_number}_{score_function}_a{alpha_str}.pkl",
        "wb",
    ) as f:
        pickle.dump(prediction_points_result, f)
    save_config_in_figure_folder(figure_id, results_config_path)
