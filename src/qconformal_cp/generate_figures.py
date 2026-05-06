from itertools import pairwise
from pathlib import Path

from matplotlib.lines import Line2D
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from qconformal_core.distributions.factory import create_distribution
from qconformal_core.utils.array_utils import points_to_prediction_set
from qconformal_core.utils.file_handling import load_yaml

from .qiskit_model import QiskitModel


def _normalize_results_path(folder: str) -> Path:
    """Normalize results folder path by prepending 'saved/results/' if needed."""
    path = Path(folder)
    if path.is_absolute() or folder.startswith("saved/"):
        return path
    return Path(f"saved/results/{folder}")


base_size = 17
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": base_size,
        "axes.titlesize": base_size,
        "axes.labelsize": base_size,
        "xtick.labelsize": base_size - 2,
        "ytick.labelsize": base_size - 2,
        "legend.fontsize": base_size - 1,
        "figure.titlesize": base_size,
    }
)

inside_title_args = {
    "fontsize": 9,
    "va": "top",
    "ha": "center",
    "bbox": {"facecolor": "white", "edgecolor": "white", "alpha": 0.0},
}

algorithm_colours = [
    "#e60049",
    "#0bb4ff",
    "#50e991",
    "#e6d800",
    "#9b19f5",
    "#ffa300",
    "#dc0ab4",
    "#b3d4ff",
    "#00bfa0",
    "#ff7c43",
    "#8dd3c7",
    "#fb8072",
    "#80b1d3",
    "#fdb462",
    "#b3de69",
    "#fccde5",
    "#d9d9d9",
    "#bc80bd",
    "#ccebc5",
    "#ffed6f",
    "#6a3d9a",
    "#ffff99",
    "#1f78b4",
    "#33a02c",
    "#fb9a99",
]


def prediction_points(results_folder: str | Path) -> None:
    """Plot prediction points."""
    results_path = _normalize_results_path(str(results_folder))
    cfg = load_yaml(results_path / "config.yaml")
    job_number = cfg["job_number"]
    hardware_name = cfg["alg"]["hardware"]
    grid_size = cfg["alg"]["grid_size"]
    score_function = cfg["alg"]["score_function"]
    alpha_str = str(cfg["alg"]["alpha"])[2:]
    M = cfg["alg"]["M"]

    import pickle

    with open(
        results_path
        / f"results_{hardware_name}_{job_number}_{score_function}_a{alpha_str}.pkl",
        "rb",
    ) as f:
        prediction_points = pickle.load(f)
    sorted_points = dict(sorted(prediction_points.items()))

    _, ax = plt.subplots(1, 1, figsize=(15, 8))
    for (x1, ys1), (x2, _) in pairwise(sorted_points.items()):
        prediction_set = points_to_prediction_set(ys1, -1.5, 1.5, grid_size)
        for graph_range in prediction_set:
            rect = patches.Rectangle(
                (x1, graph_range[0]),
                x2 - x1,
                graph_range[1] - graph_range[0],
                linewidth=0,
                facecolor="#8080ff",
                alpha=0.5,
            )
            ax.add_patch(rect)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title("Plot of Prediction Points")

    data_config = load_yaml(f"saved/models/{cfg['alg']['model_name']}/config.yaml")[
        "data"
    ]
    true_distribution = create_distribution(data_config)
    linspace = np.linspace(-10, 10, num=1000)
    if hasattr(true_distribution, "_component_mean"):
        con_mean = true_distribution._component_mean(linspace)
        ax.plot(linspace, con_mean, color="red")
        ax.plot(linspace, -con_mean, color="red")
    plt.savefig(
        results_path
        / f"figure_{hardware_name}_{score_function}_M{M}_{job_number}_a{alpha_str}.pdf"
    )


def plot_shots(results_folder: str | Path) -> None:
    """Plot model shots for Aer and IBMQ."""
    from collections import defaultdict

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(15, 8))
    ax_left, ax_right = axes

    results_path = _normalize_results_path(str(results_folder))
    cfg = load_yaml(results_path / "config.yaml")

    model_name = cfg["params"]["model_name"]
    M = cfg["params"]["M"]

    for ax in axes:
        ax.grid(True, which="both", alpha=0.25, linewidth=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="both", which="both")
        ax.set_xlabel("X")
    ax_left.set_ylabel("Y")

    shot_color = {"aer": "tab:blue", "ibmq": "tab:blue"}
    line_color = "tab:red"

    panels = [
        ("aer", ax_left),
        ("ibmq", ax_right),
    ]

    data_config = load_yaml(f"saved/models/{model_name}/config.yaml")["data"]
    true_distribution = create_distribution(data_config)
    linspace = np.linspace(-10, 10, num=1000)
    con_mean = true_distribution._component_mean(linspace)  # type: ignore

    for hardware_name, ax in panels:
        model = QiskitModel(model_name, hardware_name)
        job_id_file_path = f"saved/jobs2/{hardware_name}/{hardware_name}_{model_name}_M{M}_{cfg['params']['job_number'][0]}.csv"
        jobs_df = pd.read_csv(job_id_file_path, comment="#")

        if hardware_name != "aer":
            with open(job_id_file_path) as f:
                job_id = f.readline().lstrip("#").strip()
            model.load_ibmq_job_result(job_id)

        point_counts: dict[tuple[float, float], int] = defaultdict(int)
        for _, row in jobs_df.iterrows():
            model.extract_shots(row["id"], M)
            x = row["x"]
            for y, count in model.data.items():
                point_counts[(x, y)] += int(count)

        x_values, y_values, sizes = [], [], []
        for (x, y), count in point_counts.items():
            x_values.append(x)
            y_values.append(y)
            sizes.append(count * 1.5)

        ax.scatter(
            x_values,
            y_values,
            marker="x",
            s=sizes,
            alpha=0.7,
            color=shot_color[hardware_name],
        )

        ax.plot(linspace, con_mean, color=line_color, linewidth=2.0)
        ax.plot(linspace, -con_mean, color=line_color, linewidth=2.0)

        if hardware_name == "aer":
            ax.set_title("Simulated Model Shots")
        else:
            ax.set_title("IBM Sherbrooke Model Shots")

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    plt.savefig(results_path / f"figure_{model_name}_M{M}_AER_vs_IBMQ.pdf")


def set_size_against_M(results_folder: str | Path) -> None:
    """plot the average set size of conformal algorithms over varied M"""
    results_path = _normalize_results_path(str(results_folder))
    plotting_config = load_yaml("configs/plotting.yml")
    sub_figure_number = plotting_config["sub_figure_number"]
    figure_config = plotting_config["set_size_against_M"][sub_figure_number]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, gridspec_kw={"height_ratios": [2, 1]}, figsize=(12, 6)
    )

    ax1.tick_params(axis="x", which="both", labelbottom=False)
    ax2.tick_params(axis="y", which="major", length=5)
    ax2.tick_params(axis="y", which="minor", length=3)
    ax1.tick_params(axis="y", which="major", length=5)
    ax1.tick_params(axis="y", which="minor", length=3)
    ax1.text(
        0.01,
        0.99,
        "(a)",
        transform=ax1.transAxes,
        verticalalignment="top",
        horizontalalignment="left",
    )
    ax2.text(
        0.01,
        0.99,
        "(b)",
        transform=ax2.transAxes,
        verticalalignment="top",
        horizontalalignment="left",
    )

    ax1.set_ylabel("Average size of\nthe set predictor")
    ax2.set_ylabel("Average\ncoverage")

    ax1.set_xscale("log")
    ax2.set_xscale("log")
    ax2.set_xlabel("Number of quantum measurements (M)")

    results_config = load_yaml(results_path / "config.yaml")

    if "common_properties" in results_config:
        common_properties = results_config["common_properties"]
        M_list = common_properties["M_list"]
    else:
        M_list = None

    df = pd.read_csv(results_path / "results.csv")
    if M_list is None:
        M_list = df["M"].unique()

    set_size_cols = df.columns[1::2]
    coverage_cols = df.columns[2::2]
    select_cov_cols = []
    select_size_cols = []
    select_labels = []
    select_colours = []
    colours = plotting_config["colours"]
    for name in figure_config["algorithm_names"]:
        for i, col in enumerate(coverage_cols):
            if name in col:
                select_cov_cols.append(col)
                select_size_cols.append(set_size_cols[i])
                match name[0:3]:
                    case "knn":
                        label = r"$s_{\text{k-NN}}$"
                    case "mnn":
                        label = r"$s_{\text{M-NN}}$"
                    case "1nn":
                        label = r"$s_{\text{1-NN}}$"
                    case "kde":
                        label = r"$s_{\text{KDE}}$"
                    case "dis":
                        label = r"$s_{\text{Euc}}$"
                    case "hdm":
                        label = r"$s_{\text{HDM}}$"
                select_labels.append(label)
                select_colours.append(colours[name[0:3]])

    for idx, col in enumerate(select_size_cols):

        ax1.scatter(
            M_list, df[col], color=select_colours[idx], label=select_labels[idx]
        )
        ax1.plot(M_list, df[col], linestyle="-", color=select_colours[idx])

    for idx, col in enumerate(select_cov_cols):
        ax2.scatter(M_list, df[col], color=select_colours[idx])
        ax2.plot(M_list, df[col], linestyle="-", color=select_colours[idx])

    ax2.axhline(y=0.9, color="grey")
    ax2.set_ylim(0.89, 0.91)

    fig.legend(
        loc=figure_config["loc"],
        ncol=2,
        bbox_to_anchor=(figure_config["bbox"][0], figure_config["bbox"][1]),
        ncols=4,
        columnspacing=0.7,
    )
    plt.savefig(results_path / f"{figure_config['save_name']}.pdf")


def coverage_against_time(results_folder: str | Path) -> None:

    results_path = _normalize_results_path(str(results_folder))
    with open("configs/plotting.yml") as f:
        plotting_cfg = yaml.safe_load(f)

    sub_id = plotting_cfg["sub_figure_number"]
    fig_cfg = plotting_cfg["coverage_against_time"][sub_id]
    window = int(fig_cfg["window_size"])
    df = pd.read_csv(results_path / "results.csv")

    select_columns = []
    for name in fig_cfg["algorithm_names"]:
        matches = [c for c in df.columns if name in c]
        if len(matches) == 0:
            raise ValueError(
                f"No column contains '{name}'. Available columns: {list(df.columns)}"
            )
        if len(matches) > 1:
            raise ValueError(f"Ambiguous name '{name}' matches {matches}")
        select_columns.append(matches[0])

    palette = [
        plotting_cfg["colours"]["1nn"],
        plotting_cfg["colours"]["knn"],
        plotting_cfg["colours"]["mnn"],
    ]
    colours = palette[: len(select_columns)]
    gamma_labels = fig_cfg.get("gamma_labels", [r"$\gamma=0$", r"$\gamma=0.03$"])[
        : len(select_columns)
    ]

    fig, ax = plt.subplots(1, 1, figsize=(12, 4))

    ax.grid(True, which="both", alpha=0.25, linewidth=0.8)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_alpha(0.4)
    ax.spines["bottom"].set_alpha(0.4)
    ax.tick_params(axis="both", which="both")
    ax.set_xlabel("Test Point")
    ax.set_ylabel("Local Coverage")
    ax.set_ylim(0.85, 0.94)
    ax.set_xlim(0, 10500)
    ax.hlines(y=0.9, xmin=0, xmax=10000, color="black", linestyles="solid")
    n = len(df)
    x = df.index.values

    if window > 1 and n >= 2:
        ax.axvspan(x[0], x[min(window - 1, n - 1)], color="0.95", zorder=0)

    warmup_handles_added = False
    for label, col_name, color in zip(gamma_labels, select_columns, colours):
        series = df[col_name].rolling(window=window, min_periods=1).mean()

        warmup_end = min(window - 1, n - 1)
        if warmup_end >= 0:
            ax.plot(
                x[:warmup_end],
                series.iloc[:warmup_end],
                color="0.6",
                linewidth=1.2,
                zorder=2,
            )
            if not warmup_handles_added:
                warmup_proxy = Line2D(
                    [0], [0], color="0.6", linewidth=1.8, label="Warm-up (< window)"
                )
                warmup_handles_added = True

        start = max(window - 1, 0)
        if start < n:
            ax.plot(
                x[start:],
                series.iloc[start:],
                label=label,
                color=color,
                linewidth=1.2,
                zorder=3,
            )

    handles, labels = ax.get_legend_handles_labels()
    if warmup_handles_added:
        handles.append(warmup_proxy)
        labels.append("Warm-up (< window)")

    leg = ax.legend(
        handles,
        labels,
        frameon=False,
        ncol=1,
        loc="lower left",
        bbox_to_anchor=(0.1, -0.05),
    )
    for t in leg.get_texts():
        t.set_alpha(0.9)

    plt.savefig(results_path / f"{fig_cfg['save_name']}.pdf", bbox_inches="tight")
    plt.close(fig)
