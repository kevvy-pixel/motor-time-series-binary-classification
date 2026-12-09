import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator


BLUE = "#174e76"
GRAY = "#627484"
TEXT = "#172934"
GRID = "#d9e1e7"
RED = "#a4442d"
TEAL = "#16776e"
MODE = "at_validation_threshold"
NAMES = {
    "cnn_mamba": "CNN + Mamba",
    "cnn": "CNN",
    "cnn_gru": "CNN + GRU",
    "cnn_bigru": "CNN + BiGRU",
    "cnn_transformer": "CNN + Transformer",
    "resnet18": "ResNet-18",
    "logmel_mamba": "Log-Mel + Mamba",
    "svm_rbf": "RBF-SVM",
    "mobilenetv2": "MobileNetV2",
    "wave_cnn": "1D-CNN",
    "wave_cnn_mamba": "1D-CNN + Mamba",
    "raw_mamba": "Raw Audio + Mamba",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "xtick.color": TEXT,
    "ytick.color": TEXT,
    "axes.titlesize": 10,
    "axes.titleweight": "semibold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8.5,
    "axes.linewidth": 0.65,
    "pdf.fonttype": 42,
    "axes.unicode_minus": False,
})


def save(figure, output, name):
    figure.savefig(output / f"{name}.pdf", facecolor="white")
    figure.savefig(output / f"{name}.png", dpi=600, facecolor="white")
    plt.close(figure)


def horizontal_axis(ax, positions, labels, limits, ticks, title, *, panel=None):
    ax.set_xlim(*limits)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.set_ylim(max(positions) + 0.55, min(positions) - 0.55)
    ax.set_yticks(positions)
    ax.tick_params(axis="y", length=0, pad=7)
    ax.tick_params(axis="x", length=3, width=0.65, pad=4)
    if labels is None:
        ax.tick_params(axis="y", labelleft=False)
    else:
        ax.set_yticklabels(labels)
    for name in ("left", "top", "right"):
        ax.spines[name].set_visible(False)
    ax.spines["bottom"].set_color(GRAY)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.7)
    ax.set_title(title, loc="left", pad=10)
    if panel:
        ax.set_title(panel, loc="right", color=GRAY, pad=10, fontsize=8)


def emphasize(ax, index=0):
    label = ax.get_yticklabels()[index]
    label.set_fontweight("bold")
    label.set_color(BLUE)


def macro_score(aggregate, model):
    return aggregate[model]["macro"]["f1"]


def frontend(aggregate, output):
    models = ("cnn_mamba", "logmel_mamba", "wave_cnn_mamba", "raw_mamba")
    labels = ("Log-Mel + 2D CNN", "Log-Mel + linear projection",
              "Waveform + 1D CNN", "Waveform + linear projection")
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.75))
    fig.subplots_adjust(left=0.275, right=0.95, bottom=0.235, top=0.84, wspace=0.28)
    positions = np.arange(len(models))
    setup = (
        ("Macro F1 (%)", (40, 105), (40, 55, 70, 85, 100), 100, [macro_score(aggregate, k) for k in models]),
        ("Missed NG recordings", (0, 90), (0, 20, 40, 60, 80), 1, [aggregate[k]["ng_missed"] for k in models]),
    )
    for j, (ax, (title, limits, ticks, scale, scores)) in enumerate(zip(axes, setup)):
        horizontal_axis(ax, positions, labels if j == 0 else None, limits, ticks, title, panel="ab"[j])
        for i, score in enumerate(scores):
            color = BLUE if i == 0 else GRAY
            mean, sd = score["mean"] * scale, score["sample_std"] * scale
            ax.errorbar(mean, i, xerr=sd, fmt="o", markersize=5.3, color=color,
                        elinewidth=1.3, capsize=3, capthick=1.05, zorder=3)
            ax.annotate(f"{mean:.2f}", (mean, i), xytext=(0, 10), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8, color=color)
    emphasize(axes[0])
    fig.text(0.275, 0.055, "Shared Mamba architecture and head. Mean ± 1 sample SD across seeds.",
             fontsize=8, color=GRAY)
    save(fig, output, "Fig1_CNN_frontend_ablation")


def temporal(by_seed, seeds, output):
    pairs = [
        ("cnn_mamba", "cnn", "Mamba (Log-Mel)"),
        ("cnn_gru", "cnn", "GRU (Log-Mel)"),
        ("cnn_bigru", "cnn", "BiGRU (Log-Mel)"),
        ("cnn_transformer", "cnn", "Transformer (Log-Mel)"),
        ("wave_cnn_mamba", "wave_cnn", "Mamba (waveform)"),
    ]
    y = np.array([0, 1, 2, 3, 4.35])
    markers = ("o", "^", "s")
    offsets = (-0.17, 0.0, 0.17)
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.3))
    fig.subplots_adjust(left=0.22, right=0.96, bottom=0.33, top=0.86, wspace=0.32)
    setup = (
        ("Change in Macro F1 (pp)", (-13, 4), (-12, -8, -4, 0, 4),
         lambda result: result["macro_average"]["f1"] * 100),
        ("Change in NG misses", (-7, 21), (-5, 0, 5, 10, 15, 20),
         lambda result: result["confusion"]["fn"]),
    )
    for j, (ax, (title, limits, ticks, metric)) in enumerate(zip(axes, setup)):
        horizontal_axis(ax, y, [p[2] for p in pairs] if j == 0 else None, limits, ticks, title, panel="ab"[j])
        ax.axvline(0, color=GRAY, linewidth=1.0, linestyle=(0, (3, 3)), zorder=2)
        ax.axhline(3.67, color=GRID, linewidth=0.75, zorder=1)
        for i, (model, ref, _) in enumerate(pairs):
            delta = [metric(by_seed[str(seed)][model][MODE]) - metric(by_seed[str(seed)][ref][MODE]) for seed in seeds]
            average = statistics.mean(delta)
            color = BLUE if i == 0 else GRAY
            ax.plot([min(delta), max(delta)], [y[i], y[i]], linewidth=1.0, color=color, alpha=0.65)
            for marker, offset, value in zip(markers, offsets, delta):
                ax.scatter(value, y[i] + offset, s=24, marker=marker, facecolor="white",
                           edgecolor=color, linewidth=0.95, zorder=4)
            ax.scatter(average, y[i], s=32, marker="D", color=color, edgecolor="white",
                       linewidth=0.45, zorder=5)
            ax.annotate(f"{average:+.2f}" if abs(average) >= 0.005 else "0.00",
                        (average, y[i]), xytext=(0, 9), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7.4, color=color)
    emphasize(axes[0])
    handles = [Line2D([], [], marker=m, linestyle="none", markerfacecolor="white",
                      markeredgecolor=GRAY, markersize=5, label=f"Seed {s}") for m, s in zip(markers, seeds)]
    handles.append(Line2D([], [], marker="D", linestyle="none", color=GRAY, markersize=4.5, label="Mean"))
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.59, 0.17), ncol=4,
               frameon=False, fontsize=8, handletextpad=0.4, columnspacing=1.25)
    fig.text(0.22, 0.06, "Differences are paired by seed against the CNN with the same input and no temporal module.",
             fontsize=8, color=GRAY)
    save(fig, output, "Fig2_Mamba_temporal_ablation")


def benchmark(aggregate, order, output):
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 4.75), gridspec_kw={"width_ratios": (1, 1, 1.13)})
    fig.subplots_adjust(left=0.228, right=0.965, bottom=0.16, top=0.90, wspace=0.40)
    positions = np.arange(len(order))
    setup = (
        ("Macro F1 (%)", (40, 114), (40, 60, 80, 100)),
        ("ROC-AUC", (0.5, 1.127), (0.5, 0.7, 0.9, 1.0)),
        ("Test error counts", (0, 82), (0, 20, 40, 60, 80)),
    )
    for j, (ax, (title, limits, ticks)) in enumerate(zip(axes, setup)):
        horizontal_axis(ax, positions, [NAMES[k] for k in order] if j == 0 else None,
                        limits, ticks, title, panel="abc"[j])
        ax.axhspan(-0.5, 0.5, color="#eaf2f8", zorder=0)
        ax.spines["bottom"].set_bounds(ticks[0], ticks[-1])
    for i, key in enumerate(order):
        metrics = aggregate[key]
        color = BLUE if key == "cnn_mamba" else GRAY
        f1, auc = metrics["macro"]["f1"]["mean"] * 100, metrics["roc_auc"]["mean"]
        for ax, value, anchor, digits in ((axes[0], f1, 104, 2), (axes[1], auc, 1.025, 4)):
            ax.scatter(value, i, s=25, color=color, zorder=3)
            ax.text(anchor, i, f"{value:.{digits}f}", ha="left", va="center",
                    color=color, fontsize=7.7, fontweight="bold" if key == "cnn_mamba" else "normal")
        axes[2].scatter(metrics["ng_missed"]["mean"], i - 0.12, s=26, marker="o", color=RED,
                        zorder=3, clip_on=False)
        axes[2].scatter(metrics["ok_overkill"]["mean"], i + 0.12, s=27, marker="^", color=TEAL,
                        zorder=3, clip_on=False)
    emphasize(axes[0])
    errors = [
        Line2D([], [], marker="o", linestyle="none", color=RED, markersize=5, label="NG missed"),
        Line2D([], [], marker="^", linestyle="none", color=TEAL, markersize=5, label="OK falsely rejected"),
    ]
    fig.legend(handles=errors, loc="center", bbox_to_anchor=(0.74, 0.052), ncol=2,
               frameon=False, fontsize=8, handletextpad=0.4, columnspacing=1.05)
    fig.text(0.228, 0.052, "Means over three seeds.", fontsize=8, va="center", color=GRAY)
    save(fig, output, "Fig3_full_model_vs_baselines")


def seed_variability(aggregate, by_seed, order, seeds, output):
    scores = np.array([
        [by_seed[str(seed)][key][MODE]["macro_average"]["f1"] * 100 for seed in seeds] for key in order
    ])
    cmap = LinearSegmentedColormap.from_list("motor_f1", [
        (0, "#f3f7fa"), (0.40, "#d4e2ef"), (0.65, "#91b5d2"),
        (0.80, "#4f85aa"), (0.92, "#245779"), (1, "#0b3454"),
    ])
    norm = Normalize(40, 100)
    fig, (matrix, sd_axis) = plt.subplots(1, 2, figsize=(7.15, 4.6),
                                         gridspec_kw={"width_ratios": (1.25, 1)})
    fig.subplots_adjust(left=0.228, right=0.95, bottom=0.18, top=0.88, wspace=0.25)
    y = np.arange(len(order))
    matrix.set(xlim=(-0.5, len(seeds) - 0.5), ylim=(len(order) - 0.48, -0.52))
    matrix.set_yticks(y, [NAMES[key] for key in order])
    matrix.set_xticks(np.arange(len(seeds)), [f"Seed {seed}" for seed in seeds])
    matrix.xaxis.tick_top()
    matrix.tick_params(axis="both", length=0, pad=6)
    for spine in matrix.spines.values():
        spine.set_visible(False)
    matrix.set_title("Macro F1 by training seed (%)", loc="left", pad=25)
    best = scores.argmax(axis=0)
    for i, row in enumerate(scores):
        for j, value in enumerate(row):
            best_seed = i == best[j]
            face = cmap(norm(value))
            matrix.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=face, edgecolor="white",
                                       linewidth=1.0))
            foreground = "white" if np.dot(face[:3], [0.2126, 0.7152, 0.0722]) < 0.54 else TEXT
            if best_seed:
                matrix.add_patch(Rectangle((j - 0.47, i - 0.44), 0.94, 0.88, fill=False,
                                           edgecolor="#ffd184", linewidth=1.2, zorder=3))
            matrix.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8.2,
                        color=foreground, fontweight="bold" if best_seed else "normal", zorder=4)
    emphasize(matrix)
    horizontal_axis(sd_axis, y, None, (0, 11.5), (0, 2, 4, 6, 8, 10), "Sample SD (pp)")
    for i, key in enumerate(order):
        value = macro_score(aggregate, key)["sample_std"] * 100
        color = BLUE if key == "cnn_mamba" else GRAY
        sd_axis.hlines(i, 0, value, linewidth=1.4, color=color, alpha=0.72)
        sd_axis.scatter(value, i, color=color, s=23, zorder=3, clip_on=False)
        sd_axis.annotate(f"{value:.2f}", (value, i), xytext=(5, 0), textcoords="offset points",
                         va="center", color=color, fontsize=7.7)
    cbar_ax = fig.add_axes((0.228, 0.103, 0.255, 0.023))
    cbar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap),
                       cax=cbar_ax, orientation="horizontal", ticks=(40, 60, 80, 100))
    cbar.outline.set_visible(False)
    cbar.solids.set_rasterized(False)
    cbar.ax.tick_params(length=2.5, labelsize=7.5, pad=2)
    fig.text(0.565, 0.075, "Outlined cells mark the best result per seed.", color=GRAY, fontsize=8)
    save(fig, output, "Fig4_training_seed_variability")


def main():
    root = Path(__file__).resolve().parents[1]
    cli = argparse.ArgumentParser()
    cli.add_argument("--source", type=Path, default=root / "results/extended_baselines/comparison.json")
    cli.add_argument("--output", type=Path, default=root / "results/figures/paper_experiments")
    args = cli.parse_args()
    data = json.loads(args.source.read_text(encoding="utf-8-sig"))
    aggregate = data["aggregate"][MODE]
    by_seed, seeds = data["by_seed"], data["training_seeds"]
    if set(aggregate) != set(NAMES) or seeds != [42, 43, 44] or data["test_count"] != 194:
        raise ValueError("The experiment data differ from the archived 12-model, three-seed comparison.")
    order = sorted(NAMES, key=lambda model: macro_score(aggregate, model)["mean"], reverse=True)
    args.output.mkdir(parents=True, exist_ok=True)
    frontend(aggregate, args.output)
    temporal(by_seed, seeds, args.output)
    benchmark(aggregate, order, args.output)
    seed_variability(aggregate, by_seed, order, seeds, args.output)


if __name__ == "__main__":
    main()
