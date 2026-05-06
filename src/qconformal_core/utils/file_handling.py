import os
from pathlib import Path
from typing import Any, Dict

import torch
import yaml

from qconformal_train.circuits.angle_encoding import (
    Conventional,
    LearnedLinear,
    LearnedNonLinear,
)


def load_angle_encoder(name: str) -> LearnedLinear | LearnedNonLinear | Conventional:
    """Load a trained angle encoding model."""
    checkpoint = torch.load("./saved/models/" + name + "/model.qpy", weights_only=False)
    with open("./saved/models/" + name + "/config.yaml", "r") as file:
        config = yaml.safe_load(file)

    angle_encoding: LearnedLinear | LearnedNonLinear | Conventional

    n_qubits = config["model"]["wires"]
    n_layers = config["model"]["layers"]
    angle_encoding_type = config["model"]["ae_type"]

    match (angle_encoding_type):
        case "LL":
            angle_encoding = LearnedLinear(n_layers, n_qubits)
        case "LNL":
            angle_encoding = LearnedNonLinear(n_layers, n_qubits)
        case "C":
            angle_encoding = Conventional(n_layers, n_qubits)
        case _:
            raise ValueError(f"{angle_encoding_type} not supported.")

    angle_encoding.load_state_dict(checkpoint)

    return angle_encoding


def save_angle_encoder(pqc: Any, model_name: str, config: Dict[str, Any]) -> None:
    """Save angle encoder model and config to a yaml file."""
    save_directory = f"./saved/models/{model_name}/"
    os.makedirs(save_directory, exist_ok=True)
    model_path = os.path.join(save_directory, "model.qpy")
    config_dst = os.path.join(save_directory, "config.yaml")

    torch.save(pqc.angle_encoding.state_dict(), model_path)

    with open(config_dst, "w") as file:
        yaml.dump(config, file)


def save_qiskit_pqc(
    qiskit_circuit: Any, model_name: str, config: Dict[str, Any]
) -> None:
    """Save Qiskit PQC and config to a YAML file."""
    from qiskit import qpy

    save_directory = f"./saved/models/{model_name}/"
    os.makedirs(save_directory, exist_ok=True)
    model_path = os.path.join(save_directory, "model.qpy")
    config_dst = os.path.join(save_directory, "config.yaml")

    with open(model_path, "wb") as file:
        qpy.dump(qiskit_circuit, file)

    with open(config_dst, "w") as file:
        yaml.dump(config, file)


def load_qiskit_pqc(folder_name: str) -> Any:
    """Retrieve and return trained qiskit circuit, reversing bits to match torchquantum."""
    from qiskit import qpy

    with open("./saved/models/" + folder_name + "/model.qpy", "rb") as handle:
        qc = qpy.load(handle)[0]
        qc = qc.reverse_bits()

    return qc


def load_yaml(path: str | Path) -> Dict[str, Any]:
    """Load a YAML config file robustly."""
    path = Path(path)
    with path.open("r") as f:
        return yaml.safe_load(f) or {}


def save_yaml(config: Dict[str, Any], path: str | Path) -> None:
    """Save a dict config to YAML, creating parents if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        yaml.safe_dump(config, f, sort_keys=False)


def save_config_in_figure_folder(
    folder: str, config: str | Dict[str, Any], config_name: str = "config.yaml"
) -> None:
    """Save config to results/{folder}/ directory."""
    save_directory = Path(f"saved/results/{folder}")

    if isinstance(config, str):
        config = load_yaml(f"configs/results/{config}")

    save_yaml(config, save_directory / config_name)
