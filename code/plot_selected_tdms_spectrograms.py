import argparse
import math
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import MultipleLocator

from run_experiment import FEATURE_CONFIG, ROOT, SPLITS, read_audio, read_split


FILES = {
    "OK": (
        "T60333CB2225359041576421260665_20260416170647.tdms",
        "T60333CB2225359041576421260665_20260416170648.tdms",
        "T60333CB2225359041576421260665_20260416170646.tdms",
    ),
    "NG": (
        "T60332CB2225338027915421260665_20260417151653.tdms",
        "T60333CB2225338011913421260665_20260417151654.tdms",
        "T16245CB2226006010517421260665_20260417151644.tdms",
    ),
}
SAMPLE_RATE = FEATURE_CONFIG["sample_rate"]
WINDOW = FEATURE_CONFIG["win_length"]
HOP = FEATURE_CONFIG["hop_length"]
FFT_LENGTH = FEATURE_CONFIG["n_fft"]
PSD_REFERENCE = (20e-6) ** 2
PSD_LABEL = "PSD (dB re (20 µPa)²/Hz)"
METHOD = "48 kHz waveform · Hann window: 2,048 samples · Hop: 480 samples · One-sided STFT PSD"
INK = "#192633"
SOFT = "#4f5e6d"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.edgecolor": "#465362",
    "axes.linewidth": 0.65,
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
})


def compute_spectrum(waveform):
    window = np.hanning(WINDOW + 1)[:-1]
    frames = np.lib.stride_tricks.sliding_window_view(waveform, WINDOW)[::HOP] * window
    transformed = np.fft.rfft(frames, n=FFT_LENGTH, axis=-1)
    psd = (np.abs(transformed) ** 2) / (SAMPLE_RATE * np.sum(window**2))
    psd[:, 1:-1] *= 2
    bin_width = SAMPLE_RATE / FFT_LENGTH
    np.testing.assert_allclose(psd.sum(axis=-1) * bin_width, (frames**2).sum(axis=-1) / np.sum(window**2))
    levels = 10 * np.log10(np.maximum(psd / PSD_REFERENCE, 1e-30))
    if not np.isfinite(levels).all():
        raise ValueError("The spectrum contains non-finite values.")
    centers = (np.arange(len(frames)) * HOP + WINDOW / 2) / SAMPLE_RATE
    extent = (centers[0] - HOP / (2 * SAMPLE_RATE), centers[-1] + HOP / (2 * SAMPLE_RATE),
              -bin_width / 2000, (SAMPLE_RATE / 2 + bin_width / 2) / 1000)
    return levels.T, extent


def select_colormap(palette):
    if palette == "dark":
        return "magma"
    stops = [
        (0.00, "#4289b3"),
        (0.10, "#96c0d9"),
        (0.18, "#d6e9f3"),
        (0.29, "#fcfaf6"),
        (0.40, "#f9dbc4"),
        (0.53, "#eea682"),
        (0.70, "#d66f55"),
        (1.00, "#a33343"),
    ]
    return LinearSegmentedColormap.from_list("light_blue_warm_red", stops, N=512)


def draw_spectrum(ax, levels, extent, norm, cmap):
    rendered = ax.imshow(levels, origin="lower", extent=extent, aspect="auto", cmap=cmap,
                         norm=norm, interpolation="nearest")
    ax.set(xlim=(0, 4), ylim=(0, SAMPLE_RATE / 2000))
    ax.set_facecolor("#eff2f5")
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.yaxis.set_major_locator(MultipleLocator(6))
    ax.tick_params(length=3, width=0.7, pad=4)
    return rendered


def add_colorbar(fig, ax, image):
    ticks = MultipleLocator(10)
    colorbar = fig.colorbar(image, cax=ax, ticks=ticks, extend="both")
    colorbar.set_label(PSD_LABEL, labelpad=7)
    colorbar.ax.tick_params(length=3, width=0.65, labelsize=8)
    colorbar.outline.set_linewidth(0.65)


def draw_grid(items, norm, cmap, output):
    fig = plt.figure(figsize=(10.8, 5.9))
    grid = fig.add_gridspec(2, 4, width_ratios=(1, 1, 1, 0.045), left=0.08, right=0.92,
                           top=0.895, bottom=0.155, wspace=0.19, hspace=0.40)
    for i, item in enumerate(items):
        row, col = divmod(i, 3)
        ax = fig.add_subplot(grid[row, col])
        image = draw_spectrum(ax, item["levels"], item["extent"], norm, cmap)
        ax.set_title(f'{item["tag"]}   |   {item["time"]:%H:%M:%S}', loc="left",
                     fontsize=10, fontweight="semibold", pad=7)
        ax.tick_params(labelleft=col == 0, labelbottom=row == 1)
    add_colorbar(fig, fig.add_subplot(grid[:, -1]), image)
    fig.supylabel("Frequency (kHz)", x=0.023, y=0.525, fontsize=10)
    fig.supxlabel("Time (s)", x=0.475, y=0.077, fontsize=10)
    fig.text(0.08, 0.028, METHOD, fontsize=8, color=SOFT)
    fig.savefig(output / "OK_NG_raw_spectrograms.png", dpi=600, facecolor="white")
    fig.savefig(output / "OK_NG_raw_spectrograms.pdf", dpi=600, facecolor="white")
    plt.close(fig)


def draw_individual(item, norm, cmap, output):
    fig = plt.figure(figsize=(6.45, 3.55))
    grid = fig.add_gridspec(1, 2, width_ratios=(1, 0.035), left=0.135, right=0.87,
                           bottom=0.235, top=0.795, wspace=0.13)
    ax = fig.add_subplot(grid[0])
    image = draw_spectrum(ax, item["levels"], item["extent"], norm, cmap)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (kHz)")
    add_colorbar(fig, fig.add_subplot(grid[1]), image)
    fig.text(0.135, 0.927, f'{item["tag"]}   |   {item["time"]:%Y-%m-%d %H:%M:%S}',
             fontsize=11, fontweight="semibold")
    fig.text(0.135, 0.855, item["filename"], fontsize=8, color=SOFT)
    fig.text(0.135, 0.065, METHOD, fontsize=7.6, color=SOFT)
    filename = f'{item["tag"].replace(" ", "_")}_{item["time"]:%Y%m%d%H%M%S}.png'
    fig.savefig(output / filename, dpi=600, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--palette", choices=("dark", "light"), default="dark")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is None:
        directory = "selected_tdms_spectrograms_light" if args.palette == "light" else "selected_tdms_spectrograms"
        args.output = ROOT / "results" / "figures" / directory
    manifest, _ = read_split(ROOT / "data" / "电机数据集划分_seed42.json")
    records = {record["path"]: record for split in SPLITS for record in manifest["splits"][split]}
    args.output.mkdir(parents=True, exist_ok=True)
    items = []
    for label, names in FILES.items():
        for index, filename in enumerate(names, start=1):
            waveform = read_audio(args.source, records[f"{label}/{filename}"])
            levels, extent = compute_spectrum(waveform)
            time = datetime.strptime(Path(filename).stem.rsplit("_", 1)[1], "%Y%m%d%H%M%S")
            items.append({"tag": f"{label} {index}", "filename": filename, "time": time,
                          "levels": levels, "extent": extent})
            print(f'{label} {index}: {filename} · {len(waveform)} samples · spectrum {levels.shape}')
    pooled = np.concatenate([item["levels"].ravel() for item in items])
    lower, upper = np.percentile(pooled, [5, 99.9])
    norm = Normalize(vmin=5 * math.floor(lower / 5), vmax=5 * math.ceil(upper / 5))
    print(f"Shared PSD color scale: {norm.vmin:g} to {norm.vmax:g} dB")
    cmap = select_colormap(args.palette)
    draw_grid(items, norm, cmap, args.output)
    for item in items:
        draw_individual(item, norm, cmap, args.output)


if __name__ == "__main__":
    main()
