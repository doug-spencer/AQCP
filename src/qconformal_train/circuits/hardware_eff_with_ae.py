from __future__ import annotations

import torch
from typing import cast
import torchquantum as tq
import torchquantum.functional as tqf

from qconformal_train.circuits.angle_encoding import (
    Conventional,
    LearnedLinear,
    LearnedNonLinear,
)
from qconformal_core.utils.eigenvector_conversion import comp_basis_to_grid_value


class HardwareEfficientWithAE(tq.QuantumModule):  # type: ignore[misc]
    def __init__(
        self,
        n_qubits: int,
        n_layers: int,
        bsz: int,
        angle_encode_type: str,
        y_range: tuple[float, float],
    ) -> None:
        super().__init__()
        self.q_device = tq.QuantumDevice(n_wires=n_qubits, bsz=bsz)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.bsz = bsz
        self.y_range = y_range

        self.angle_encoding: LearnedLinear | LearnedNonLinear | Conventional
        if angle_encode_type == "LL":
            self.angle_encoding = LearnedLinear(n_layers, n_qubits)
        elif angle_encode_type == "LNL":
            self.angle_encoding = LearnedNonLinear(n_layers, n_qubits)
        elif angle_encode_type == "C":
            self.angle_encoding = Conventional(n_layers, n_qubits)
        else:
            raise ValueError(f"{angle_encode_type} is not supported.")

        self.cz_layers = tq.QuantumModuleList()
        for _ in range(n_layers):
            self.cz_layers.append(
                tq.Op2QAllLayer(
                    op=tq.CZ,
                    n_wires=n_qubits,
                    has_params=False,
                    trainable=False,
                    circular=False,
                )
            )

    tq.static_support

    def forward(
        self, x: torch.Tensor, q_device: tq.QuantumDevice | None = None
    ) -> None:
        """Encode input angles and run the hardware-efficient circuit."""
        q_device = self.q_device if q_device is None else q_device
        q_device.reset_states(x.size(0))

        angles = self.angle_encoding(x.float())

        # Apply hardware-efficient ansatz
        for layer in range(self.n_layers):
            base = layer * self.n_qubits * 3
            for wire in range(self.n_qubits):
                tqf.rz(
                    q_device,
                    wires=wire,
                    params=angles[:, base + wire],
                    static=self.static_mode,
                    parent_graph=self.graph,
                )
                tqf.ry(
                    q_device,
                    wires=wire,
                    params=angles[:, base + self.n_qubits + wire],
                    static=self.static_mode,
                    parent_graph=self.graph,
                )
                tqf.rz(
                    q_device,
                    wires=wire,
                    params=angles[:, base + 2 * self.n_qubits + wire],
                    static=self.static_mode,
                    parent_graph=self.graph,
                )
            self.cz_layers[layer](q_device)

    def calculate_probabilities(
        self, batch_input: torch.Tensor, target_eigenvectors_denary: torch.Tensor
    ) -> torch.Tensor:
        """Return probabilities of the target eigenvectors for each batch item."""
        self.forward(batch_input)

        statevector = self.q_device.get_states_1d()
        indices = target_eigenvectors_denary.to(torch.int64)
        row_indices = torch.arange(len(indices))
        probability_amplitudes = statevector[row_indices, indices]
        return cast(torch.Tensor, probability_amplitudes.abs() ** 2)

    def sample_from_model(self, x_data: torch.Tensor, n_shots: int = 1) -> list[float]:
        """Sample outcomes after running the circuit for each input in ``x_data``."""
        expanded_samples = []
        for x in x_data:
            self.forward(x.unsqueeze(0))
            samples = tq.measurements.measure(self.q_device, n_shots=n_shots)
            for key, freq in samples[0].items():
                value = comp_basis_to_grid_value(
                    key, self.n_qubits, self.y_range[0], self.y_range[1]
                )
                expanded_samples.extend([value] * freq)
        return expanded_samples
