from __future__ import annotations

import typer

from . import data_generation
from . import generate_figures
from . import generate_results

app = typer.Typer(add_completion=False)


@app.command()
def results(
    config_name: str = typer.Option(..., help="Name of results config YAML file"),
    results_folder: str = typer.Option(..., help="Results directory identifier"),
    method_name: str = typer.Option(..., help="Name of the method to run"),
) -> None:
    """Generate results."""
    if hasattr(generate_results, method_name):
        func = getattr(generate_results, method_name)
        func(config_name, results_folder)
    else:
        typer.echo(f"Method {method_name} not found in generate_results.")
        raise typer.Exit(code=1)


@app.command()
def figures(
    results_folder: str = typer.Option(..., help="Path to results folder"),
    method_name: str = typer.Option(..., help="Name of the method to run"),
) -> None:
    """Generate figures from results."""
    if hasattr(generate_figures, method_name):
        func = getattr(generate_figures, method_name)
        func(results_folder)
    else:
        typer.echo(f"Method {method_name} not found in generate_figures.")
        raise typer.Exit(code=1)


@app.command()
def data(
    hardware: str = typer.Option(..., help="Hardware to use: 'aer', 'ibmq', or 'fake'"),
    model_name: str = typer.Option(..., help="Name of the quantum model"),
    n_jobs: int = typer.Option(..., help="Number of jobs to execute"),
    shots: int = typer.Option(..., help="Number of shots for each job (M)"),
    tag: str = typer.Option(..., help="Tag to append to the output filename"),
) -> None:
    """Generate and save quantum jobs."""
    try:
        data_generation.run_and_save_jobs(hardware, model_name, n_jobs, shots, tag)
        typer.echo(
            f"Successfully generated {n_jobs} jobs for model '{model_name}' "
            f"on {hardware} with {shots} shots."
        )
    except Exception as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
