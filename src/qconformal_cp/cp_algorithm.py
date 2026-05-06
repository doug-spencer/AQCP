import math
from typing import Any

import numpy as np
import pandas as pd

from . import scoring_functions
from .qiskit_model import QiskitModel
from qconformal_core.utils.array_utils import points_to_prediction_set


class CPAlgorithm:

    def __init__(self, algorithm_configuration: dict[str, Any]) -> None:
        """
        Initialize the CPAlgorithm with the given configuration.
        """
        self.start_idx = 0

        self.calibration_data_size = algorithm_configuration["calibration_data_size"]
        self.alpha = algorithm_configuration["alpha"]
        self.score_function = algorithm_configuration["score_function"]
        self.M = algorithm_configuration["M"]
        self.model_name = algorithm_configuration["model_name"]
        self.grid_size = algorithm_configuration["grid_size"]
        self.gamma = algorithm_configuration["gamma"]
        self.number_of_jobs = algorithm_configuration["number_of_jobs"]

        self.model = QiskitModel(self.model_name, algorithm_configuration["hardware"])
        self.y_points = np.linspace(
            self.model.y_range[0], self.model.y_range[1], self.grid_size
        )
        self.k = self.compute_k(self.M)
        self.create_jobs_df_list()

        self.alpha_0 = self.alpha

    def create_jobs_df_list(self) -> None:
        """Precompute scores from jobs dataframe."""
        self.jobs_df_list = []

        for i in range(1, self.number_of_jobs + 1):
            self.job_id_file_path = f"saved/jobs/{self.model.hardware}/{self.model.hardware}_{self.model_name}_M{self.M}_{i}.csv"
            self.jobs_df = pd.read_csv(self.job_id_file_path, comment="#")
            if self.model.hardware in ["ibmq", "fake"]:
                with open(self.job_id_file_path) as f:
                    job_id = f.readline().lstrip("#").strip()
                self.model.job_result = []
                self.model.load_ibmq_job_result(job_id)

            self.jobs_df["score"] = self.jobs_df.apply(
                lambda row: self.score(row["y"], row["id"]), axis=1
            )
            self.jobs_df["grid_scores"] = self.jobs_df.apply(
                lambda row: np.array([self.score(y, row["id"]) for y in self.y_points]),
                axis=1,
            )
            self.jobs_df_list.append(self.jobs_df)

    def compute_k(self, val: int) -> int:
        """Compute k for k-NN based on sqrt(val)."""
        return math.floor(math.sqrt(val))

    def split_data(self, jobs_list: Any) -> None:
        """Split data into calibration and validation sets."""
        if jobs_list is None:
            jobs_list = range(self.number_of_jobs)
        self.combined_data = pd.concat(
            [self.jobs_df_list[i] for i in jobs_list],
            ignore_index=True,
        )
        self.combined_data["role"] = ""
        self.combined_data.iloc[
            0 : self.calibration_data_size, self.combined_data.columns.get_loc("role")
        ] = "calibration"
        self.combined_data.iloc[
            self.calibration_data_size :, self.combined_data.columns.get_loc("role")
        ] = "validation"

    def validate_online(self, update_cal_data: bool) -> tuple[np.ndarray, np.ndarray]:
        """Main AQCP algorithm loop, calculating set size and coverage."""
        self.alpha_t = self.alpha_0

        validation_data = self.combined_data[self.combined_data["role"] == "validation"]
        coverage_data = np.zeros(validation_data.shape[0])
        set_size_data = np.zeros(validation_data.shape[0])

        num_cal_seen = 0
        for i, row in self.combined_data.iterrows():
            if row["role"] == "calibration":
                num_cal_seen += 1
                continue

            score = row["score"]

            self.calibrate(alpha_t=self.alpha_t)

            grid_scores = row["grid_scores"]
            prediction_points = self.y_points[grid_scores <= self.threshold]
            prediction_set = points_to_prediction_set(
                prediction_points,
                self.model.y_range[0],
                self.model.y_range[1],
                self.grid_size,
            )
            set_size_data[i - num_cal_seen] = sum(
                interval[1] - interval[0] for interval in prediction_set
            )

            if score <= self.threshold:
                coverage_data[i - num_cal_seen] = 1
                err = 0
            else:
                err = 1
            self.alpha_t = self.alpha_t + self.gamma * (self.alpha - err)

            if update_cal_data:
                self.combined_data.loc[self.combined_data.index[i], "role"] = (
                    "calibration"
                )
                self.calibration_data_size += 1

        return coverage_data, set_size_data

    def calibrate(self, alpha_t: float | None = None) -> None:
        """
        Compute the threshold based on calibration data.
        """
        calibration_data = self.combined_data[
            self.combined_data["role"] == "calibration"
        ]
        scores = calibration_data["score"].values

        if alpha_t is None:
            alpha_t = self.alpha_0

        scores.sort()
        index = int(np.ceil((self.calibration_data_size + 1) * (1 - alpha_t)))
        if index < 1:
            index = 1
        if index > self.calibration_data_size:
            self.threshold = math.inf
            return

        self.threshold = scores[index - 1]

    def generate_prediction_points(self) -> dict[Any, Any]:
        """
        Generate a prediction set based on the specified scoring function.
        """

        validation_data = self.combined_data[self.combined_data["role"] == "validation"]
        prediction_points = {}
        for _, row in validation_data.iterrows():
            grid_scores = row["grid_scores"]
            prediction_points[row["x"]] = self.y_points[grid_scores <= self.threshold]

        return prediction_points

    def score(self, y: float, id: str, tiebreak: bool = True) -> float:
        """
        This method extracts model data for the given job and applies the selected scoring function.
        """
        self.model.extract_shots(id, self.M)

        match self.score_function:
            case "knn":
                score = scoring_functions.nearest_neighbours(y, self.model.data, self.k)
            case "1nn":
                score = scoring_functions.nearest_neighbours(y, self.model.data, 1)
            case "mnn":
                score = scoring_functions.nearest_neighbours(y, self.model.data, self.M)
            case "hdm":
                score = scoring_functions.hdm(y, self.model.data, self.model.y_range)
            case "kde":
                score = scoring_functions.kde(y, self.model.data)
            case "dis":
                score = scoring_functions.euclidean_distance(y, self.model.data)
            case _:
                raise ValueError(
                    "There is no score function currently implemented by this name. "
                    "Please choose det, 1nn, knn, mnn, or hdm."
                )

        return score + np.random.normal(loc=0.0, scale=1e-4)
