from __future__ import annotations

from typing import Any, cast

import torch
import torchquantum as tq


class HardwareEfficient(tq.QuantumModule):  # type: ignore[misc]
    def __init__(self, n_qubits: int, n_layers: int) -> None:
        super().__init__()
        self.q_device = tq.QuantumDevice(n_wires=n_qubits, bsz=1)
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        self.rz_layers1 = tq.QuantumModuleList()
        self.ry_layers = tq.QuantumModuleList()
        self.rz_layers2 = tq.QuantumModuleList()
        self.cnot_layers = tq.QuantumModuleList()

        for _ in range(n_layers):
            self.rz_layers1.append(
                tq.Op1QAllLayer(
                    op=tq.RZ, n_wires=n_qubits, has_params=True, trainable=True
                )
            )
            self.ry_layers.append(
                tq.Op1QAllLayer(
                    op=tq.RY, n_wires=n_qubits, has_params=True, trainable=True
                )
            )
            self.rz_layers2.append(
                tq.Op1QAllLayer(
                    op=tq.RZ, n_wires=n_qubits, has_params=True, trainable=True
                )
            )
            self.cnot_layers.append(
                tq.Op2QAllLayer(
                    op=tq.CZ,
                    n_wires=n_qubits,
                    has_params=False,
                    trainable=False,
                    circular=False,
                )
            )

    def forward(self, q_device: tq.QuantumDevice | None = None) -> None:
        """Run the ansatz onto the provided device (or the internal one)."""
        q_device = self.q_device if q_device is None else q_device
        q_device.reset_states(1)
        for k in range(self.n_layers):
            self.rz_layers1[k](q_device)
            self.ry_layers[k](q_device)
            self.rz_layers2[k](q_device)
            self.cnot_layers[k](q_device)

    def calculate_probabilities(
        self, target_eigenvectors_denary: torch.Tensor
    ) -> torch.Tensor:
        """Return probabilities for the provided computational basis indices."""
        self.forward()
        statevector = self.q_device.get_states_1d().flatten()
        indices = target_eigenvectors_denary.to(torch.int64)
        probability_amplitudes = statevector[indices]
        return cast(torch.Tensor, probability_amplitudes.abs() ** 2)

    def calculate_expected_value(self, eigenvalues: torch.Tensor) -> torch.Tensor:
        """Compute <psi|O|psi> given the eigenvalues of a diagonal observable O."""
        self.forward()
        statevector = self.q_device.get_states_1d().flatten()
        return torch.dot(statevector.abs() ** 2, eigenvalues)

    def sample_from_model(self, n_shots: int) -> Any:
        """Sample measurement outcomes after a forward pass."""
        self.forward()
        return tq.measurements.measure(self.q_device, n_shots=n_shots)
