from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torchquantum.plugin import tq2qiskit

from qconformal_train.circuits.hardware_eff import HardwareEfficient
from qconformal_core.utils.eigenvector_conversion import (
    comp_basis_to_grid_value,
    denary_basis_to_grid,
)
from qconformal_core.utils.file_handling import save_qiskit_pqc

from .base_trainer import BaseTrainer


class DeterministicTrainer(BaseTrainer):
    """
    Deterministic trainer: learns to reproduce evenly spaced eigenstate values.
    """

    def __init__(self, config_file: Dict[str, Any], model_name: str):
        super().__init__(config_file, model_name)

        self.pqc = HardwareEfficient(n_qubits=self.n_qubits, n_layers=self.n_layers)

        train_y = denary_basis_to_grid(
            self.dist.rvs(n=self.n_training_samples),
            self.n_qubits,
            self.y_range[0],
            self.y_range[1],
        )
        self.dataset = TensorDataset(torch.from_numpy(train_y))
        self.trainer = self.config["training"]["trainer"]

        self.optimizer = optim.Adam(self.pqc.parameters(), lr=self.learning_rate)
        self.criterion = nn.MSELoss()
        self.data_loader = DataLoader(
            dataset=self.dataset,
            batch_size=self.batch_size,
            shuffle=True,
            generator=self.rm.torch_gen,
        )

        self.eigenvalues = comp_basis_to_grid_value(
            torch.arange(start=0, end=2**self.n_qubits, step=1),
            self.n_qubits,
            self.y_range[0],
            self.y_range[1],
        )

    def train_one_epoch(self) -> float:
        total_loss = 0.0
        for batch_samples in self.data_loader:
            expectation = self.pqc.calculate_expected_value(self.eigenvalues)
            loss = self.criterion(
                expectation.repeat(batch_samples[0].size(0)),
                comp_basis_to_grid_value(
                    batch_samples[0],
                    self.pqc.n_qubits,
                    self.y_range[0],
                    self.y_range[1],
                ),
            )
            total_loss += float(loss.item())
            loss.backward()
            self.optimizer.step()
        return total_loss

    def save(self) -> None:
        qiskit_circuit = tq2qiskit(self.q_device, self.pqc)
        save_qiskit_pqc(qiskit_circuit, self.model_name, self.config)
