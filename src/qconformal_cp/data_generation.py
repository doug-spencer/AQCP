from __future__ import annotations

import csv
import json
import os
from typing import Any, Dict, List, Tuple, Union, cast

import numpy as np
import torch
import yaml
from numpy.typing import NDArray
from qiskit_aer import AerSimulator  # type: ignore
from qiskit_ibm_runtime import Batch
from qiskit_ibm_runtime import RuntimeEncoder
from qiskit_ibm_runtime import SamplerV2 as Sampler
from qiskit_ibm_runtime.fake_provider import FakeQuitoV2

from qconformal_core.distributions.factory import create_distribution

from .qiskit_model import QiskitModel
from .ibmq_service import service


def unsupervised_aer_jobs(
    model: QiskitModel, n_jobs: int, M: int, dist_name: str
) -> Tuple[str, List[str]]:
    """Run unsupervised jobs using the Qiskit Aer simulator and store the resulting counts."""
    aer_save_directory = f"saved/jobs/aer/aer_counts_{dist_name}.yml"
    aer_data: Dict[str, Any] = {}
    try:
        with open(aer_save_directory, "r") as file:
            loaded_data = yaml.safe_load(file)
            if loaded_data is not None:
                aer_data = loaded_data
    except FileNotFoundError:
        pass

    backend = AerSimulator(method="statevector")

    # Initialize circuit if not already loaded
    if model.circuit is None:
        model.circuit, model.angle_encoder = model.load_and_transpile_circuit()

    job_ids: List[str] = []
    for _ in range(n_jobs):
        job = backend.run([model.circuit], shots=M)
        job_id = job.job_id()
        job_ids.append(job_id)
        aer_data[job_id] = dict(job.result().get_counts())

    # Write the updated job data back to the YAML file.
    with open(aer_save_directory, "w") as file:
        yaml.dump(aer_data, file)

    return "aer-no unique job id", job_ids


def unsupervised_ibmq_jobs(
    model: QiskitModel, n_jobs: int, M: int, fake: bool
) -> Tuple[str, range]:
    """Run unsupervised jobs using the IBMQ backend and return the job IDs."""
    if fake:
        backend = FakeQuitoV2()
    else:
        if service is None:
            raise RuntimeError("IBMQ service is not initialized.")
        backend = cast(Any, service).backend("ibm_sherbrooke")

    isa_circuits = []

    # Initialize circuit if not already loaded
    if model.circuit is None:
        model.circuit, model.angle_encoder = model.load_and_transpile_circuit()

    for i in range(n_jobs):
        circ = model.circuit.copy()
        circ.name = f"combined_normals_circuit_M{M}_{i}"
        isa_circuits.append(circ)

    with Batch(backend=backend):
        sampler = Sampler()
        job = sampler.run(isa_circuits, shots=M)
    job_id = job.job_id()

    if fake:
        save_file_path = f"saved/jobs/fake/fake_{job_id}.json"
    else:
        save_file_path = f"saved/jobs/ibmq/ibmq_{job_id}.json"
    with open(save_file_path, "w") as file:
        json.dump(job.result(), file, cls=RuntimeEncoder)

    return job_id, range(n_jobs)


def supervised_aer_jobs(
    model: QiskitModel, x_points: NDArray[np.float64], M: int, dist_name: str
) -> Tuple[str, List[str]]:
    """Run supervised jobs using the Qiskit Aer simulator for provided x_points and store the counts."""
    # Load existing job data from YAML file.
    aer_save_directory = f"saved/jobs/aer/aer_counts_{dist_name}.yml"
    aer_data: Dict[str, Any] = {}
    try:
        with open(aer_save_directory, "r") as file:
            loaded_data = yaml.safe_load(file)
            if loaded_data is not None:
                aer_data = loaded_data
    except FileNotFoundError:
        pass

    simulator = AerSimulator(method="statevector")

    # Initialize circuit and angle_encoder if not already loaded
    if model.circuit is None or model.angle_encoder is None:
        model.circuit, model.angle_encoder = model.load_and_transpile_circuit()

    bound_isa_pqcs = []
    for x in torch.FloatTensor(x_points):
        angles = model.angle_encoder(x)
        angles_np = angles.detach().numpy()
        bound_isa_pqcs.append(
            model.circuit.assign_parameters(angles_np[0], inplace=False)
        )

    job_ids: List[str] = []
    with Batch(backend=simulator):
        for bound_isa_pqc in bound_isa_pqcs:
            job = simulator.run(bound_isa_pqc, shots=M)
            job_id = job.job_id()
            job_ids.append(job_id)
            aer_data[job_id] = dict(job.result().get_counts())

    # Write the updated job data back to the YAML file.
    with open(aer_save_directory, "w") as file:
        yaml.dump(aer_data, file)

    return "aer-no unique job id", job_ids


def supervised_ibmq_jobs(
    model: QiskitModel, x_points: NDArray[np.float64], M: int, fake: bool
) -> Tuple[str, range]:
    """Run supervised jobs using the IBMQ backend for provided x_points."""
    if fake:
        backend = FakeQuitoV2()
    else:
        if service is None:
            raise RuntimeError("IBMQ service is not initialized.")
        backend = cast(Any, service).backend("ibm_sherbrooke")

    bound_isa_pqcs = []

    # Initialize circuit and angle_encoder if not already loaded
    if model.circuit is None or model.angle_encoder is None:
        model.circuit, model.angle_encoder = model.load_and_transpile_circuit()

    # Convert x_points into a Torch FloatTensor for processing.
    for x in torch.FloatTensor(x_points):
        angles = model.angle_encoder(x)
        angles_np = angles.detach().numpy()
        bound_isa_pqcs.append(
            model.circuit.assign_parameters(angles_np[0], inplace=False)
        )

    with Batch(backend=backend):
        sampler = Sampler()
        job = sampler.run(bound_isa_pqcs, shots=M)
    job_id = job.job_id()

    if fake:
        save_file_path = f"saved/jobs/fake/fake_{job_id}.json"
    else:
        save_file_path = f"saved/jobs/ibmq/ibmq_{job_id}.json"
    with open(save_file_path, "w") as file:
        json.dump(job.result(), file, cls=RuntimeEncoder)

    return job_id, range(len(x_points))


def run_and_save_jobs(
    hardware: str, model_name: str, n_jobs: int, M: int, tag: str
) -> None:
    """Set up the quantum model, run jobs based on the hardware and model type, and save job details to a CSV file."""
    # Initialize the model and distribution.
    model = QiskitModel(model_name, hardware)

    # Check if output file already exists to prevent overwriting
    file_name = f"saved/jobs/{hardware}/{hardware}_{model.model_name}_M{M}_{tag}.csv"
    if os.path.exists(file_name):
        raise FileExistsError(
            f"Output file '{file_name}' already exists. "
            "Please use a different tag or remove the existing file."
        )

    data_config = model.training_configuration["data"]
    distribution = create_distribution(data_config)

    x_points: NDArray[Any]
    y_points: NDArray[Any]

    if model.type == "supervised":
        x_points, y_points = distribution.rvs(n=n_jobs)
    elif model.type == "unsupervised":
        x_points = np.full(shape=n_jobs, fill_value=-1, dtype=int)
        y_points = cast(NDArray[Any], distribution.rvs(n=n_jobs))
    else:
        raise ValueError(f"Unsupported model type: {model.type}")

    job_id: str
    ids: Union[List[str], range]

    # Run jobs based on the hardware and model type.
    if hardware == "aer":
        if model.type == "unsupervised":
            job_id, ids = unsupervised_aer_jobs(
                model, n_jobs, M, data_config["distribution"]
            )
        else:
            job_id, ids = supervised_aer_jobs(
                model, x_points, M, data_config["distribution"]
            )

    elif hardware in ("ibmq", "fake"):
        fake = hardware == "fake"
        if model.type == "unsupervised":
            job_id, ids = unsupervised_ibmq_jobs(model, n_jobs, M, fake)
        else:
            job_id, ids = supervised_ibmq_jobs(model, x_points, M, fake)

    else:
        raise ValueError(f"Unsupported hardware: {hardware}")

    # Save the x, y, and job ID data to a CSV file.
    file_name = f"saved/jobs/{hardware}/{hardware}_{model.model_name}_M{M}_{tag}.csv"
    with open(file_name, "w", newline="") as csvfile:
        job_writer = csv.writer(csvfile, delimiter=",")
        job_writer.writerow([f"#{job_id}"])
        job_writer.writerow(["x", "y", "id"])
        for x, y, j_id in zip(x_points, y_points, ids):
            job_writer.writerow([x, y, j_id])
