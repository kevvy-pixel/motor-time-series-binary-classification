import argparse
import json
import math
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "environment" / "matplotlib_cache"))

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt

from run_experiment import DEFAULT_AUDIO, FEATURE_CONFIG, INPUT_SHAPE, SPLITS, read_audio, read_split


def get_input(sample):
    manifest_path = ROOT / "data" / "电机数据集划分_seed42.json"
    manifest, fingerprint = read_split(manifest_path)
    indexed = [
        (split, record)
        for split in SPLITS
        for record in manifest["splits"][split]
    ]
    matches = [
        index for index, (_, record) in enumerate(indexed)
        if record["path"] == sample or Path(record["path"]).name == sample
    ]
    if len(matches) != 1:
        raise ValueError("Provide a unique TDMS filename or a path relative to the dataset")
    index = matches[0]
    split, record = indexed[index]
    read_audio(DEFAULT_AUDIO, record)

    feature_path = ROOT / "data" / "logmel_48k_4s.npy"
    feature_metadata = json.loads(feature_path.with_suffix(".json").read_text(encoding="utf-8"))
    features = np.load(feature_path, mmap_mode="r", allow_pickle=False)
    if (
        feature_metadata["manifest_sha256"] != fingerprint
        or feature_metadata["feature_config"] != FEATURE_CONFIG
        or features.shape != (len(indexed), *INPUT_SHAPE)
    ):
        raise ValueError("The cached spectrograms do not match the training configuration")
    checkpoint = torch.load(ROOT / "results" / "cnn" / "best.pt", map_location="cpu", weights_only=True)
    if checkpoint["manifest_sha256"] != fingerprint:
        raise ValueError("The CNN checkpoint does not match the frozen split")
    sample_tensor = torch.from_numpy(features[index].copy())
    sample_tensor.sub_(checkpoint["mel_mean"][None, :, None]).div_(checkpoint["mel_std"][None, :, None])
    if not torch.isfinite(sample_tensor).all():
        raise ValueError("The standardized input contains invalid values")
    return record, split, sample_tensor.numpy()


def plot(matrix, name, destination):
    regular = font_manager.FontProperties(fname=r"C:\Windows\Fonts\msyh.ttc")
    bold = font_manager.FontProperties(fname=r"C:\Windows\Fonts\msyhbd.ttc")
    fs = FEATURE_CONFIG["sample_rate"]
    step = FEATURE_CONFIG["hop_length"] / fs
    left = (FEATURE_CONFIG["win_length"] / fs - step) / 2
    right = left + matrix.shape[1] * step
    limit = max(1, math.ceil(np.max(np.abs(matrix)) * 2) / 2)

    fig, ax = plt.subplots(figsize=(12, 6), dpi=145)
    fig.subplots_adjust(left=0.095, right=0.88, bottom=0.185, top=0.795)
    fig.text(0.095, 0.914, "CNN 输入时频图", fontproperties=bold, fontsize=25, color="#14273b")
    fig.text(0.095, 0.855, name, fontsize=10, color="#47576b", fontfamily="DejaVu Sans Mono")
    image = ax.imshow(
        matrix, origin="lower", aspect="auto", interpolation="nearest",
        extent=(left, right, -0.5, matrix.shape[0] - 0.5),
        cmap="RdBu_r", vmin=-limit, vmax=limit,
    )
    ax.set(
        xlim=(0, 4), xticks=np.arange(0, 4.01, 0.5),
        ylim=(-0.5, 127.5), yticks=[0, 16, 32, 48, 64, 80, 96, 112, 127],
    )
    ax.set_xlabel("时间（秒）", labelpad=9, fontproperties=regular, fontsize=12, color="#14273b")
    ax.set_ylabel("Mel 频带（由低到高）", labelpad=11, fontproperties=regular, fontsize=12, color="#14273b")
    ax.tick_params(colors="#47576b", labelsize=9)
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
        spine.set_edgecolor("#788597")
    colorbar = fig.colorbar(image, ax=ax, pad=0.022, fraction=0.045)
    colorbar.set_label("标准化 Log-Mel 值", labelpad=11, fontproperties=regular, fontsize=11, color="#14273b")
    colorbar.ax.tick_params(colors="#47576b", labelsize=9)
    colorbar.outline.set_linewidth(0.6)
    fig.text(
        0.095, 0.047, "输入形状  1 × 128 × 396     ·     4 秒，48 kHz     ·     颜色以训练集各频带的均值为零",
        fontproperties=regular, fontsize=10, color="#47576b",
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=145, facecolor="white")
    plt.close(fig)
    return float(limit)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sample")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    record, split, value = get_input(args.sample)
    filename = Path(record["path"]).name
    destination = args.output or ROOT / "results" / "input_examples" / f"{Path(filename).stem}_cnn_input.png"
    limit = plot(value[0], filename, destination)
    print(f"{record['path']} | split={split} | shape={value.shape} | "
          f"range=({value.min():.4f}, {value.max():.4f}) | color limit={limit}")
    print(destination)


if __name__ == "__main__":
    main()

