from __future__ import annotations

from typing import Any, Dict

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torchquantum.plugin import tq2qiskit

from qconformal_train.circuits import HardwareEfficient
from qconformal_core.utils.eigenvector_conversion import denary_basis_to_grid
from qconformal_core.utils.file_handling import save_qiskit_pqc
from qconformal_train.metrics import NegativeLogSumCriterion

from .base_trainer import BaseTrainer


class ProbabilisticTrainer(BaseTrainer):
    """Probabilistic trainer: optimises a distribution over eigenstates via NegativeLogSumCriterion."""

    def __init__(self, config_file: Dict[str, Any], model_name: str) -> None:
        super().__init__(config_file, model_name)

        self.y_training_samples = self.dist.rvs(
            n=self.n_training_samples, rng=self.rm.np_rng
        )
        train_y = denary_basis_to_grid(
            self.y_training_samples,
            self.n_qubits,
            self.y_range[0],
            self.y_range[1],
        )
        self.dataset = TensorDataset(torch.from_numpy(train_y))

        self.data_loader = DataLoader(
            dataset=self.dataset,
            batch_size=self.batch_size,
            shuffle=True,
            generator=self.rm.torch_gen,
        )

        self.trainer = self.config["training"]["trainer"]
        self.pqc = HardwareEfficient(n_qubits=self.n_qubits, n_layers=self.n_layers)
        self.optimizer = optim.Adam(self.pqc.parameters(), lr=self.learning_rate)
        self.criterion = NegativeLogSumCriterion()

    def train_one_epoch(self) -> float:
        total_loss = 0.0
        for batch_samples in self.data_loader:
            self.optimizer.zero_grad()
            model_probabilities = self.pqc.calculate_probabilities(batch_samples[0])
            loss = self.criterion(model_probabilities)
            total_loss += float(loss.item())
            loss.backward()
            self.optimizer.step()
        return total_loss

    def save(self) -> None:
        qiskit_circuit = tq2qiskit(self.q_device, self.pqc)
        save_qiskit_pqc(qiskit_circuit, self.model_name, self.config)
