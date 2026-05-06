# Adaptive Quantum Conformal Prediction

This repository provides tooling for the submission titled **Adaptive Quantum Conformal Prediction for Quantum Machine Learning**. It contains two command-line applications:

- `qconformal_cp` — perform conformal prediction experiments, generate results, produce figures, and create quantum backend jobs.
- `qconformal_train` — train quantum machine learning models using the TorchQuantum backend.

These applications have **separate dependency sets** and therefore run in **separate virtual environments**. The package manager **uv** is used to create and manage these environments automatically.

---

## Installation (Linux)

Install `uv` if not already available:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Verify installation:

```bash
uv --version
```

---

## Environment Setup

This project uses two isolated environments:

| CLI tool           | Purpose                                 | Environment directory|
|--------------------|-----------------------------------------|----------------------|
| `qconformal_train` | Training quantum models                 | `.venv-train`        |
| `qconformal_cp`    | Results, figures, and job generation    | `.venv-cp`           |

Create environments:

```bash
uv venv .venv-cp --python 3.12
uv pip install --python .venv-cp/bin/python ".[cp]"
```

```bash
uv venv .venv-train --python 3.12
uv pip install --python .venv-cp/bin/python ".[train]"
```

Add alias' (optional but simplifies usage commands):

```bash
alias qcp='UV_PROJECT_ENVIRONMENT=.venv-cp uv run qconformal_cp'
alias qtrain='UV_PROJECT_ENVIRONMENT=.venv-train uv run qconformal_train'
```

You should only need to run these commands once.

---

## Usage

### Training CLI

Show help:

```bash
qtrain --help
```

Train a model example:

```bash
qtrain --config-name combined_normals.yml --out example --seed 55
```

Saves the model and conig to saved/models/example.

### Conformal Prediction CLI

Show help:

```bash
qcp --help
qcp data --help
```

Generate data example:

```bash
qcp data --hardware aer --model-name sinusoidal --n-jobs 1 --shots 10 --tag example
```

Takes 1 (x,y) sample from the distribution used to train the sinusoidal model then run 10 shots of the sinusoidal model on using each x sampled. Saves the results to saved/jobs/aer/aer_sinusoidal_M10_example.csv where --tag has been appended to the file name.

> [NOTE] shots
> ibmq data generation will require population of the service ibmq_sevice file.
> Additionally IBMQ recently changed their API so current code may need changes for further ibmq data generation.

Generate results example:

```bash
qcp results --config-name coverage_against_time.yml --results-folder example --method-name coverage_against_time
```

Runs generate_results.coverage_against_time with parameters determined by configs/coverage_against_time.yml. Saves the results to saved/results/example folder.


Generate figures example:

```bash
qcp figures --results-folder example --method-name coverage_against_time```
```

runs generate_results.coverage_against_time with parameters determined by configs/plotting.yml and saves figure to saved/results/example folder.
