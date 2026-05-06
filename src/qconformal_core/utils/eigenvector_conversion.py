from typing import Dict, List, Union, cast, overload

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray


@overload
def comp_basis_to_grid_value(
    input_data: str, num_qubits: int, min_val: float, max_val: float
) -> float: ...
@overload
def comp_basis_to_grid_value(
    input_data: int, num_qubits: int, min_val: float, max_val: float
) -> float: ...
@overload
def comp_basis_to_grid_value(
    input_data: Dict[str, float], num_qubits: int, min_val: float, max_val: float
) -> Dict[float, float]: ...
@overload
def comp_basis_to_grid_value(
    input_data: Dict[str, int], num_qubits: int, min_val: float, max_val: float
) -> Dict[float, float]: ...
@overload
def comp_basis_to_grid_value(
    input_data: List[str], num_qubits: int, min_val: float, max_val: float
) -> List[float]: ...
@overload
def comp_basis_to_grid_value(
    input_data: List[int], num_qubits: int, min_val: float, max_val: float
) -> List[float]: ...
@overload
def comp_basis_to_grid_value(
    input_data: np.ndarray, num_qubits: int, min_val: float, max_val: float
) -> List[float]: ...
@overload
def comp_basis_to_grid_value(
    input_data: torch.Tensor, num_qubits: int, min_val: float, max_val: float
) -> torch.Tensor: ...


def comp_basis_to_grid_value(
    input_data: Union[
        str,
        int,
        Dict[str, float],
        Dict[str, int],
        List[str],
        List[int],
        np.ndarray,
        torch.Tensor,
    ],
    num_qubits: int,
    min_val: float,
    max_val: float,
) -> Union[float, Dict[float, float], List[float], torch.Tensor]:
    """Convert eigenstates (e.g. 011001) to output space values (denary) on an evenly spaced grid. Supports multiple input types."""
    N = 2**num_qubits

    def convert_to_output_space(index: int) -> float:
        return float(min_val + index * (max_val - min_val) / (N - 1))

    def process_bitstring(bitstring: str) -> float:
        return convert_to_output_space(int(bitstring, 2))

    if isinstance(input_data, str):
        return process_bitstring(input_data)
    elif isinstance(input_data, int):
        return convert_to_output_space(input_data)
    elif isinstance(input_data, dict):
        return {process_bitstring(key): value for key, value in input_data.items()}
    elif isinstance(input_data, (list, np.ndarray)):
        if isinstance(input_data[0], str):
            return [process_bitstring(str(bs)) for bs in input_data]
        return [convert_to_output_space(int(i)) for i in input_data]
    elif isinstance(input_data, torch.Tensor):
        return torch.tensor(
            [convert_to_output_space(int(i.item())) for i in input_data.flatten()]
        ).view(input_data.size())
    else:
        raise TypeError(f"Unsupported input type: {type(input_data)}")


def denary_basis_to_grid(
    values: ArrayLike, n_qubits: int, min_val: float, max_val: float, base: int = 2
) -> NDArray[np.float64]:
    """Map denary indexes (0, 1, ..., 2**n_qubits - 1) to the output space on an evenly spaced grid."""
    arr = np.asarray(values, dtype=np.float64)
    statevectors = np.round((arr - min_val) * (2**n_qubits - 1) / (max_val - min_val))
    return cast(NDArray[np.float64], statevectors)
