import argparse
import math
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.path import Path as DrawPath
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, PathPatch
from matplotlib.ticker import FormatStrFormatter


WIDTH, HEIGHT = 1800, 960
INK = "#172B40"
MUTED = "#4A6075"
BORDER = "#B8C6D3"
PANEL = "#F6F8FB"
BLUE = "#35619C"
BLUE_FILL = "#E2EDFB"
GREEN = "#397456"
GREEN_FILL = "#E6F3E9"
RED = "#AB4657"
RED_FILL = "#FDEAF0"
RED_DARK = "#8D3548"
ORANGE = "#9B512B"
ORANGE_FILL = "#FCECDD"
GRAY_ARROW = "#71869B"
SAMPLE = "T16245CB2226006010517421260665_20260417151644.tdms"


class Diagram:
    def __init__(self):
        plt.rcParams.update({
            "font.family": ["Microsoft YaHei", "DejaVu Sans"],
            "svg.fonttype": "none",
            "axes.unicode_minus": False,
        })
        self.figure = plt.figure(figsize=(18, 9.6), facecolor="white")
        self.axes = self.figure.add_axes([0, 0, 1, 1])
        self.axes.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0))
        self.axes.axis("off")

    def label(self, x, y, value, size=12, color=INK, weight="normal", align="center"):
        self.axes.text(x, y, value, size=size, color=color, weight=weight,
                       ha=align, va="center", zorder=7)

    def box(self, x, y, w, h, fill, edge, radius=12, linewidth=1.15, z=2):
        self.axes.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
            facecolor=fill, edgecolor=edge, linewidth=linewidth, zorder=z,
        ))

    def circle(self, x, y, r, fill, edge, z=4):
        self.axes.add_patch(Circle((x, y), r, facecolor=fill, edgecolor=edge, linewidth=1.15, zorder=z))

    def arrow(self, points, color=GRAY_ARROW, width=1.3, size=10, z=3):
        if len(points) > 2:
            self.axes.add_patch(PathPatch(
                DrawPath(points[:-1]), fill=False, edgecolor=color, lw=width,
                capstyle="round", joinstyle="round", zorder=z,
            ))
        self.axes.add_patch(FancyArrowPatch(
            points[-2], points[-1], arrowstyle="-|>", mutation_scale=size,
            color=color, linewidth=width, shrinkA=0, shrinkB=0, zorder=z,
        ))

    def card(self, x, y, w, h, title, subtitle, fill, edge, title_size=14):
        self.box(x, y, w, h, fill, edge)
        if subtitle:
            self.label(x + w / 2, y + h * .36, title, title_size, weight="bold")
            self.label(x + w / 2, y + h * .72, subtitle, 10.8, color=edge)
        else:
            self.label(x + w / 2, y + h / 2, title, title_size, weight="bold")

    def panel(self, x, w, title):
        self.box(x + 2, 106, w, 826, "#E3EAF1", "none", 22, z=0)
        self.box(x, 102, w, 826, PANEL, BORDER, 22, linewidth=1.2, z=1)
        self.label(x + 24, 134, title, 18, weight="bold", align="left")

    def chart_axes(self, x, y, w, h):
        axis = self.figure.add_axes([x / WIDTH, 1 - (y + h) / HEIGHT, w / WIDTH, h / HEIGHT], zorder=10)
        axis.tick_params(labelsize=8, colors=MUTED, length=2, width=.55, pad=3)
        for spine in axis.spines.values():
            spine.set_linewidth(.6)
            spine.set_color("#90A5B8")
        return axis


def left_panel(drawing, waveform, spectrogram):
    x, w = 40, 515
    drawing.panel(x, w, "声压波形与时频输入")
    drawing.label(68, 181, "原始声压波形", 12.8, weight="bold", align="left")
    drawing.label(527, 181, "4 秒 / 48 kHz / 192,000 点", 9.6, color=MUTED, align="right")
    axis = drawing.chart_axes(109, 219, 409, 151)
    segments = waveform.reshape(-1, 160)
    t = (np.arange(len(segments)) * 160 + 79.5) / 48000
    peak = math.ceil(float(np.max(np.abs(waveform))) / .05) * .05
    axis.axhline(0, color="#A7B7C6", lw=.55, zorder=1)
    axis.vlines(t, segments.min(axis=1), segments.max(axis=1), color=ORANGE, lw=.44, zorder=3)
    axis.set(xlim=(0, 4), ylim=(-peak, peak), xticks=np.arange(5), yticks=[-peak, 0, peak])
    axis.set_ylabel("声压（Pa）", color=MUTED, fontsize=8, labelpad=4)
    axis.set_xlabel("时间（秒）", color=MUTED, fontsize=8, labelpad=3)
    axis.set_facecolor("#FFFFFF")

    drawing.arrow([(297, 411), (297, 442)])
    drawing.card(68, 444, 459, 69, "STFT → Mel 滤波 → log₁₀",
                 "Hann 窗 2,048 点，帧移 480 点", BLUE_FILL, BLUE)
    drawing.arrow([(297, 516), (297, 547)])
    drawing.label(68, 565, "标准化 Log-Mel 时频图", 12.8, weight="bold", align="left")
    drawing.label(527, 565, "使用训练集频带统计量", 9.5, color=MUTED, align="right")
    axis = drawing.chart_axes(109, 599, 385, 157)
    first_edge = (2048 / 48000 - .01) / 2
    limit = math.ceil(float(np.max(np.abs(spectrogram))))
    heatmap = axis.imshow(
        spectrogram, origin="lower", aspect="auto", interpolation="nearest",
        extent=(first_edge, first_edge + spectrogram.shape[1] * .01, -.5, 127.5),
        cmap="RdBu_r", vmin=-limit, vmax=limit,
    )
    axis.set(xlim=(0, 4), xticks=np.arange(5), yticks=[0, 32, 64, 96, 127])
    axis.set_ylabel("Mel 频带", color=MUTED, fontsize=8, labelpad=4)
    axis.set_xlabel("时间（秒）", color=MUTED, fontsize=8, labelpad=3)
    bar_axis = drawing.chart_axes(505, 599, 9, 157)
    bar = drawing.figure.colorbar(heatmap, cax=bar_axis, ticks=(-4, 0, 4))
    bar.ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    bar.ax.tick_params(labelsize=7, colors=MUTED, length=2, width=.5, pad=2)
    bar.outline.set_linewidth(.55)

    drawing.arrow([(297, 799), (297, 829)])
    drawing.card(68, 831, 459, 63, "CNN 输入  1 × 128 × 396",
                 "单通道 × Mel 频带 × 时间帧", GREEN_FILL, GREEN, title_size=13.5)


def convolution_card(drawing, y, number, shape):
    x, w, h = 612, 470, 98
    drawing.box(x, y, w, h, BLUE_FILL, BLUE)
    for offset in (16, 8, 0):
        drawing.box(x + 23 + offset, y + 29 - offset / 2, 62, 42,
                    "#D6E6FC" if offset else "#B5CEF0", BLUE,
                    radius=5, linewidth=.9, z=4)
    drawing.label(x + 115, y + 22, f"卷积块 {number}", 14, weight="bold", align="left")
    drawing.label(x + 115, y + 48, "3 × 3 卷积、步幅 2、BN、GELU",
                  10.5, color=MUTED, align="left")
    drawing.label(x + 115, y + 75, shape, 11.2, color=BLUE, weight="bold", align="left")


def middle_panel(drawing):
    drawing.panel(582, 530, "CNN 时频编码")
    drawing.card(612, 172, 470, 71, "标准化 Log-Mel", "1 × 128 × 396", BLUE_FILL, BLUE)
    drawing.arrow([(847, 245), (847, 275)])
    convolution_card(drawing, 278, 1, "32 × 64 × 198")
    drawing.arrow([(847, 379), (847, 411)])
    convolution_card(drawing, 414, 2, "64 × 32 × 99")
    drawing.arrow([(847, 516), (847, 545)])
    drawing.card(612, 548, 470, 76, "频率池化（4 × 1）与展平",
                 "64 × 8 × 99   →   99 × 512", BLUE_FILL, BLUE)
    drawing.arrow([(847, 627), (847, 658)])
    drawing.card(612, 661, 470, 73, "逐时间步线性投影",
                 "Linear   512 → 192", GREEN_FILL, GREEN)
    drawing.arrow([(847, 737), (847, 778)])
    drawing.box(612, 781, 470, 113, "#F1F7F3", GREEN, 13)
    for index, text in enumerate(("z₁", "z₂", "z₃", "…", "z₉₉")):
        x = 638 + index * 86
        drawing.box(x, 799, 72, 42, GREEN_FILL, GREEN, radius=7, linewidth=.9)
        drawing.label(x + 36, 820, text, 12.3, weight="bold")
    drawing.label(847, 869, "按时间排序的 99 步序列   99 × 192", 12, color=GREEN, weight="bold")


def residual_block(drawing, y, index):
    center = y + 58
    drawing.box(1176, y, 539, 118, "#FFF3F6", "#D58A98", 11)
    drawing.label(1240, y + 17, f"第 {index} 层残差块", 10.4, color=RED_DARK, weight="bold", align="left")
    for x, w, title, sub in (
        (1237, 102, "LayerNorm", None),
        (1355, 136, "Mamba", "Selective SSM"),
        (1507, 91, "Dropout", "0.1"),
    ):
        drawing.box(x, center - 21, w, 42, "#F9DDE5", RED, radius=7, linewidth=.95)
        if sub:
            drawing.label(x + w / 2, center - 7, title, 10.8, weight="bold")
            drawing.label(x + w / 2, center + 11, sub, 7.7, color=RED_DARK)
        else:
            drawing.label(x + w / 2, center, title, 10.5, weight="bold")
    drawing.circle(1205, center, 13, RED_FILL, RED)
    drawing.label(1205, center, "H", 10.1, color=RED_DARK, weight="bold")
    drawing.circle(1661, center, 15, RED, RED)
    drawing.label(1661, center - .5, "+", 14, color="white", weight="bold")
    for start, end in ((1220, 1234), (1341, 1352), (1493, 1504), (1601, 1643)):
        drawing.arrow([(start, center), (end, center)], color=RED, width=1.1, size=7)
    drawing.arrow([(1205, center + 15), (1205, y + 99), (1661, y + 99), (1661, center + 17)],
                  color=GRAY_ARROW, width=1.1, size=7)
    return center


def right_panel(drawing):
    drawing.panel(1139, 621, "Mamba 时序建模与分类")
    drawing.box(1159, 161, 579, 386, RED_FILL, RED, 15)
    drawing.label(1180, 186, "两层残差 Mamba", 14.4, color=RED_DARK, weight="bold", align="left")
    drawing.label(1715, 187, "d_model = 192，d_state = 16", 9.8, color=RED_DARK, align="right")
    upper = residual_block(drawing, 224, 1)
    lower = residual_block(drawing, 386, 2)
    drawing.arrow([(1678, upper), (1701, upper), (1701, 361), (1205, 361), (1205, lower - 16)],
                  color=RED, width=1.1, size=8)
    drawing.arrow([(1678, lower), (1701, lower), (1701, 560), (1453, 560), (1453, 575)],
                  color=RED, width=1.15, size=9)

    drawing.card(1207, 577, 492, 44, "LayerNorm   99 × 192", None, GREEN_FILL, GREEN, title_size=12)
    drawing.arrow([(1453, 623), (1453, 635)], size=8)
    drawing.card(1207, 637, 492, 57, "沿时间轴做均值池化", "99 × 192   →   192",
                 GREEN_FILL, GREEN, title_size=12.6)
    drawing.arrow([(1453, 696), (1453, 708)], size=8)
    drawing.card(1207, 710, 492, 59, "二分类头   Dropout + Linear", "192 → 1 logit",
                 ORANGE_FILL, ORANGE, title_size=12.5)
    drawing.arrow([(1453, 771), (1453, 781)], size=8)
    drawing.card(1207, 783, 492, 44, "Sigmoid 得到 NG 分数 p", None, ORANGE_FILL, ORANGE, title_size=12.2)
    drawing.arrow([(1453, 829), (1453, 844), (1330, 844), (1330, 852)], width=1.05, size=8)
    drawing.arrow([(1453, 829), (1453, 844), (1574, 844), (1574, 852)], width=1.05, size=8)
    drawing.card(1223, 854, 214, 46, "OK（p < τ）", None, GREEN_FILL, GREEN, title_size=12)
    drawing.card(1467, 854, 214, 46, "NG（p ≥ τ）", None, RED_FILL, RED, title_size=12)
    return upper


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--output-stem", required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.project / "code"))
    from plot_cnn_input import get_input
    from run_experiment import DEFAULT_AUDIO, read_audio

    record, _, value = get_input(SAMPLE)
    waveform = read_audio(DEFAULT_AUDIO, record)
    drawing = Diagram()
    drawing.label(40, 48, "CNN＋Mamba 电机声学二分类", 25, weight="bold", align="left")
    left_panel(drawing, waveform, value[0])
    middle_panel(drawing)
    upper = right_panel(drawing)
    drawing.arrow([(528, 862), (568, 862), (568, 207), (608, 207)], color=BLUE, width=1.65, size=11)
    drawing.arrow([(1083, 822), (1125, 822), (1125, upper), (1189, upper)],
                  color=RED, width=1.65, size=11)

    for ext in (".png", ".svg"):
        destination = args.output_stem.with_suffix(ext)
        drawing.figure.savefig(destination, dpi=170, facecolor="white",
                               metadata={"Title": "CNN＋Mamba 电机声学二分类"})
        print(destination)
    plt.close(drawing.figure)


if __name__ == "__main__":
    main()

