import json
import yaml
from typing import Any, Optional

from qiskit import QuantumCircuit
from qiskit.circuit.library import TwoLocal
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator  # type: ignore
from qiskit_ibm_runtime import RuntimeDecoder
from qiskit_ibm_runtime.fake_provider import FakeQuitoV2

from qconformal_cp.ibmq_service import service
from qconformal_core.utils.eigenvector_conversion import comp_basis_to_grid_value
from qconformal_core.utils.file_handling import (
    load_angle_encoder,
    load_qiskit_pqc,
    load_yaml,
)


class QiskitModel:
    def __init__(self, model_name: str, hardware: str) -> None:
        """Initialize the QiskitModel instance and load model configuration and data."""
        self.model_name = model_name
        self.training_configuration = load_yaml(
            f"./saved/models/{self.model_name}/config.yaml"
        )
        self.type = self.training_configuration["model"]["type"]
        self.y_range = self.training_configuration["data"]["y_range"]
        self.hardware = hardware
        self.num_qubits = self.training_configuration["model"]["wires"]
        self.data: dict[float, float] = {}
        self.data_binary: dict[str, int] = {}

        self.circuit: Optional[Any] = None
        self.angle_encoder: Optional[Any] = None
        self.job_result: list[Any] = []

        if hardware == "aer":
            self.load_aer_data()

    def load_aer_data(self) -> None:
        """Load the aer data from the saved aer data file."""
        distribution = self.training_configuration["data"]["distribution"]
        self.aer_data = {}
        aer_save_directory = f"saved/jobs/aer/aer_counts_{distribution}.yml"
        with open(aer_save_directory, "r") as file:
            data = yaml.safe_load(file)
        if data is not None:
            self.aer_data.update(data)

    def load_ibmq_job_result(self, job_id: str) -> None:
        """Load the job data from the saved job result file."""
        if self.hardware == "aer":
            raise ValueError("hardware can't be aer for this method")

        with open(
            f"saved/jobs/{self.hardware}/{self.hardware}_{job_id}.json", "r"
        ) as file:
            new_result = json.load(file, cls=RuntimeDecoder)

        if not hasattr(self, "job_result") or self.job_result is None:
            self.job_result = []

        self.job_result += new_result

    def load_and_transpile_circuit(self) -> tuple[Any, Any]:
        """Load and transpile the parameterized quantum circuit based on the model type."""

        if self.hardware == "aer":
            self.backend = AerSimulator(method="statevector")
        elif self.hardware in ["fake", "fakeM3"]:
            self.backend = FakeQuitoV2()
        else:
            self.backend = service.backend("ibm_sherbrooke")  # type: ignore

        if self.type == "unsupervised":
            circuit = load_qiskit_pqc(self.model_name)
            if self.hardware == "aer":
                circuit.save_statevector()
            circuit.measure_all()
            pass_manager = generate_preset_pass_manager(
                optimization_level=2, backend=self.backend, seed_transpiler=0
            )
            transpiled_circuit = pass_manager.run(circuit)
            # Return None for angle_encoder since it is not necessary in unsupervised mode.
            return transpiled_circuit, None

        elif self.type == "supervised":
            model_config = self.training_configuration["model"]
            angle_encoder = load_angle_encoder(self.model_name)
            two_local = TwoLocal(
                model_config["wires"],
                ["rz", "ry", "rz"],
                "cz",
                "linear",
                reps=model_config["layers"] - 1,
                insert_barriers=True,
            )
            circuit = QuantumCircuit(model_config["wires"])
            circuit &= two_local
            circuit = circuit.reverse_bits()
            circuit.measure_all()
            pass_manager = generate_preset_pass_manager(
                3, backend=self.backend, seed_transpiler=0
            )
            transpiled_circuit = pass_manager.run(circuit)
            return transpiled_circuit, angle_encoder

        else:
            raise ValueError(
                "Invalid configuration. Please refer to the README for the proper format."
            )

    def extract_shots(self, id: str, M: float) -> None:
        """Extract shots for a given calibration point id."""
        if self.hardware == "aer":
            self.data_binary = self.aer_data[id]
        else:
            self.data_binary = (self.job_result)[int(id)].data.meas.get_counts()

        self.data = comp_basis_to_grid_value(
            self.data_binary, self.num_qubits, self.y_range[0], self.y_range[1]
        )
