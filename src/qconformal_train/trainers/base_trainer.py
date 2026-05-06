from __future__ import annotations

from typing import Any, Dict

import torchquantum as tq

from qconformal_core.distributions import factory
from qconformal_core.utils.random_manager import rm


class BaseTrainer:
    """Base class for all TorchQuantum trainers."""

    # optimizer: Optional[Optimizer] = None
    optimizer: Any
    pqc: tq.QuantumModule

    def __init__(
        self, config: Dict[str, Any], model_name: str, seed: int | None = None
    ) -> None:
        self.config = config
        self.model_name = model_name
        self.rm = rm

        # Training config
        self.n_epochs: int = config["training"]["epochs"]
        self.batch_size: int = config["training"]["batch_size"]
        self.n_training_samples: int = config["training"]["training_samples"]
        self.learning_rate: float = config["training"]["learning_rate"]

        # Data / model config
        self.y_range = config["data"]["y_range"]
        self.n_qubits: int = config["model"]["wires"]
        self.n_layers: int = config["model"]["layers"]
        self.dist = factory.create_distribution(config["data"])

        # Quantum device
        self.q_device = tq.QuantumDevice(self.n_qubits)

    @classmethod
    def create(
        cls, config: dict[str, Any], model_name: str, seed: int | None = None
    ) -> "BaseTrainer":
        """Factory: take a parsed config dict, a save path, and optional seed, and return the right subclass trainer."""

        subclass = config["training"]["trainer"]
        if subclass == "deterministic":
            from .deterministic_trainer import DeterministicTrainer

            return DeterministicTrainer(config, model_name)
        elif subclass == "probabilistic":
            from .probabilistic_trainer import ProbabilisticTrainer

            return ProbabilisticTrainer(config, model_name)
        elif subclass == "regression":
            from .regression_trainer import RegressionTrainer

            return RegressionTrainer(config, model_name)
        else:
            raise ValueError(
                f"{subclass} is not supported. "
                "It must be deterministic, probabilistic or regression."
            )

    # --- overridables ---------------------------------------------------------

    def train_one_epoch(self) -> float:
        """Override in subclasses. Should return scalar loss accumulated for the epoch."""
        raise NotImplementedError

    # --- run loop  -------------------------------------------------

    def train(self) -> tq.QuantumModule:
        """Run the training loop for n_epochs."""
        losses = []
        for epoch in range(self.n_epochs):
            self.optimizer.zero_grad()
            epoch_loss = self.train_one_epoch()
            losses.append(epoch_loss)

        return self.pqc

    def save(self, *args: Any, **kwargs: Any) -> None:
        """Override in subclasses to save the trained artefacts."""
        raise NotImplementedError
