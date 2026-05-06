import typer

from qconformal_core.utils.file_handling import load_yaml

from .trainers.base_trainer import BaseTrainer

app = typer.Typer(add_completion=False)


@app.command()
def train(
    config_name: str = typer.Option(
        ...,
        help="name of YAML config file in configs/train/, e.g. combined_normals.yml",
    ),
    out: str = typer.Option("saved/models/", help="Output directory"),
    seed: int = typer.Option(55, help="Random seed"),
) -> None:
    """Train a model using TorchQuantum backend."""
    config_dict = load_yaml(f"./configs/trainers/{config_name}")
    trainer = BaseTrainer.create(config_dict, out, seed)
    trainer.train()
    trainer.save()


if __name__ == "__main__":
    app()
