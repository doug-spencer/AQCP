from __future__ import annotations

from typing import Any, Dict

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from qconformal_train.circuits.hardware_eff_with_ae import HardwareEfficientWithAE
from qconformal_core.utils.eigenvector_conversion import denary_basis_to_grid
from qconformal_core.utils.file_handling import save_angle_encoder
from qconformal_train.metrics import NegativeLogSumCriterion

from .base_trainer import BaseTrainer


class RegressionTrainer(BaseTrainer):
    """Regression trainer: angle-encoder model with inputs (x) and targets (y)."""

    def __init__(self, config_file: Dict[str, Any], model_name: str) -> None:
        super().__init__(config_file, model_name)

        self.x_range = self.config["data"]["x_range"]

        train_x, train_y = self.dist.rvs(n=self.n_training_samples, rng=self.rm.np_rng)
        train_y = denary_basis_to_grid(
            train_y, self.n_qubits, self.y_range[0], self.y_range[1]
        )

        self.dataset = TensorDataset(
            torch.from_numpy(train_x), torch.from_numpy(train_y)
        )
        self.data_loader = DataLoader(
            dataset=self.dataset,
            batch_size=self.batch_size,
            shuffle=True,
            generator=self.rm.torch_gen,
        )

        self.ae_type = self.config["model"]["ae_type"]
        self.pqc = HardwareEfficientWithAE(
            self.n_qubits, self.n_layers, self.batch_size, self.ae_type, self.y_range
        )
        self.optimizer = optim.Adam(self.pqc.parameters(), lr=self.learning_rate)
        self.criterion = NegativeLogSumCriterion()

    def train_one_epoch(self) -> float:
        total_loss = 0.0
        for _, (batch_inputs, batch_targets) in enumerate(self.data_loader):
            model_probabilities = self.pqc.calculate_probabilities(
                batch_inputs, batch_targets
            )
            loss = self.criterion(model_probabilities)
            total_loss += float(loss.item())
            loss.backward()
            self.optimizer.step()
        return total_loss

    def save(self) -> None:
        save_angle_encoder(self.pqc, self.model_name, self.config)
