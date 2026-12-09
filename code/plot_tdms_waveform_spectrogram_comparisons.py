import argparse
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.ticker import MultipleLocator, StrMethodFormatter
from PIL import Image

from plot_selected_tdms_spectrograms import (
    FILES,
    INK,
    ROOT,
    SOFT,
    SPLITS,
    add_colorbar,
    compute_spectrum,
    draw_spectrum,
    read_audio,
    read_split,
    select_colormap,
)


PRESSURE_LIMITS = {"OK": (0.30, 0.30, 0.30), "NG": (0.30, 0.15, 0.15)}
STFT_LIMITS = (-30, 50)


def screenshot_plot(path):
    with Image.open(path) as source:
        pixels = np.asarray(source.convert("RGB"))
    height, width = pixels.shape[:2]
    interior = pixels[height // 4:3 * height // 4:7, width // 4:3 * width // 4:7]
    colors, counts = np.unique(interior.reshape(-1, 3), axis=0, return_counts=True)
    background = colors[counts.argmax()]
    mask = np.all(pixels == background, axis=-1)
    rows = np.flatnonzero(mask.sum(axis=1) > width * 0.45)
    cols = np.flatnonzero(mask.sum(axis=0) > height * 0.45)
    if rows.size == 0 or cols.size == 0:
        raise ValueError(f"Cannot locate the waveform plotting area in {path}")
    top, bottom = rows[0], rows[-1] + 1
    left, right = cols[0], cols[-1] + 1
    if bottom - top < height * 0.8 or right - left < width * 0.85:
        raise ValueError(f"Unexpected waveform plotting area in {path}")
    print(f"{path.name}: source plot box ({left}, {top})–({right}, {bottom})")
    return pixels[top:bottom, left:right]


def draw_waveform(ax, screenshot, limit):
    ax.imshow(screenshot, origin="upper", extent=(0, 4, -limit, limit),
              aspect="auto", interpolation="antialiased")
    ax.set(xlim=(0, 4), ylim=(-limit, limit))
    ax.tick_params(axis="x", bottom=False, labelbottom=False)
    ax.tick_params(axis="y", length=3, width=0.65, pad=4)
    ax.yaxis.set_major_locator(MultipleLocator(limit / 3))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))


def draw_class(label, originals, raw_source, records, output):
    fig = plt.figure(figsize=(11.25, 5.3), facecolor="white")
    grid = fig.add_gridspec(2, 4, width_ratios=(1, 1, 1, 0.046), height_ratios=(1, 1.18),
                           left=0.079, right=0.918, bottom=0.16, top=0.81,
                           wspace=0.31, hspace=0.18)
    cmap = select_colormap("light")
    norm = Normalize(*STFT_LIMITS)
    fig.text(0.079, 0.917, f"{label} recordings", fontsize=19, fontweight="semibold", color=INK)
    for index, (name, limit) in enumerate(zip(FILES[label], PRESSURE_LIMITS[label], strict=True), start=1):
        stem = Path(name).stem
        timestamp = datetime.strptime(stem.rsplit("_", 1)[1], "%Y%m%d%H%M%S")
        waveform = read_audio(raw_source, records[f"{label}/{name}"])
        levels, extent = compute_spectrum(waveform)
        top = fig.add_subplot(grid[0, index - 1])
        bottom = fig.add_subplot(grid[1, index - 1], sharex=top)
        draw_waveform(top, screenshot_plot(originals / f"{stem}.png"), limit)
        image = draw_spectrum(bottom, levels, extent, norm, cmap)
        top.set_title(f"{label} {index}  |  {timestamp:%H:%M:%S}",
                      loc="left", fontsize=10.4, fontweight="semibold", pad=8)
        if index == 1:
            top.set_ylabel("Sound pressure (Pa)", labelpad=7)
            bottom.set_ylabel("Frequency (kHz)", labelpad=7)
        else:
            bottom.tick_params(labelleft=False)
    add_colorbar(fig, fig.add_subplot(grid[1, -1]), image)
    fig.supxlabel("Time (s)", x=0.475, y=0.072, fontsize=10)
    fig.text(0.079, 0.025, "Waveforms retain the pressure ranges of the original screenshots. "
             "All spectrograms share the same PSD scale.", fontsize=8, color=SOFT)
    fig.savefig(output / f"{label}_waveform_spectrogram_comparison.png", dpi=600)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--screenshots", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results/figures/tdms_waveform_spectrogram_comparisons")
    args = parser.parse_args()
    splits, _ = read_split(ROOT / "data" / "电机数据集划分_seed42.json")
    records = {record["path"]: record for split in SPLITS for record in splits["splits"][split]}
    args.output.mkdir(parents=True, exist_ok=True)
    for label in FILES:
        draw_class(label, args.screenshots, args.source, records, args.output)


if __name__ == "__main__":
    main()
