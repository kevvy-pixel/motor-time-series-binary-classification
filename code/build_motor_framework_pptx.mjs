import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const [dataPath, draftPath, previewPath] = process.argv.slice(2);
const { makeSpeakerNotesParagraphs } = await import(pathToFileURL(
  path.join(process.env.MOTOR_PPT_SKILL, "container_tools", "artifact_tool_utils.mjs"),
).href);
const data = JSON.parse(await fs.readFile(dataPath, "utf8"));

const WIDTH = 1800;
const HEIGHT = 960;
const FONT = "Microsoft YaHei";
const C = {
  white: "#FFFFFF", ink: "#172B40", muted: "#4A6075", border: "#B8C6D3", panel: "#F6F8FB",
  blue: "#35619C", blueFill: "#E2EDFB", green: "#397456", greenFill: "#E6F3E9",
  red: "#AB4657", redFill: "#FDEAF0", redDark: "#8D3548",
  orange: "#9B512B", orangeFill: "#FCECDD", arrow: "#71869B", axis: "#90A5B8",
};
const none = { style: "solid", fill: "none", width: 0 };
const lineStyle = (fill, width = 1.4) => ({ style: "solid", fill, width });

const deck = Presentation.create({ slideSize: { width: WIDTH, height: HEIGHT } });
const slide = deck.slides.add();
slide.background.fill = C.white;

function box(name, left, top, width, height, fill, edge, radius = 12, stroke = 1.5) {
  return slide.shapes.add({
    name, geometry: radius ? "roundRect" : "rect",
    position: { left, top, width, height }, fill,
    line: edge ? lineStyle(edge, stroke) : none,
    ...(radius ? { borderRadius: radius } : {}),
  });
}

function label(name, value, x, y, w, size, options = {}) {
  const h = options.height ?? size * 1.9;
  const s = slide.shapes.add({
    name, geometry: "textbox",
    position: { left: x, top: y - h / 2, width: w, height: h, ...(options.rotation ? { rotation: options.rotation } : {}) },
    fill: "none", line: none,
  });
  s.text = value;
  s.text.style = {
    typeface: FONT, fontSize: size + "pt", color: options.color ?? C.ink,
    alignment: options.align ?? "center", verticalAlignment: "middle",
    autoFit: "none", wrap: "none", insets: 0, bold: options.bold ?? false,
  };
  return s;
}

function custom(name, bounds, viewport, commands, fill, line) {
  return slide.shapes.add({
    name, geometry: "custom", position: bounds, fill, line,
    customPaths: [{ width: viewport[0], height: viewport[1], commands }],
  });
}

function pathShape(name, points, stroke, width = 1.5, fill = "none", closed = false) {
  const left = Math.min(...points.map(([x]) => x));
  const top = Math.min(...points.map(([, y]) => y));
  const w = Math.max(1, Math.max(...points.map(([x]) => x)) - left);
  const h = Math.max(1, Math.max(...points.map(([, y]) => y)) - top);
  const commands = points.map(([x, y], index) => (
    { [index === 0 ? "moveTo" : "lineTo"]: { x: x - left, y: y - top } }
  ));
  if (closed) commands.push({ close: {} });
  return custom(name, { left, top, width: w, height: h }, [w, h], commands,
                fill, stroke ? lineStyle(stroke, width) : none);
}

function arrow(name, points, color = C.arrow, width = 1.6, tipSize = 7) {
  const [px, py] = points.at(-2);
  const [tx, ty] = points.at(-1);
  const length = Math.hypot(tx - px, ty - py);
  const ux = (tx - px) / length;
  const uy = (ty - py) / length;
  const bx = tx - ux * tipSize;
  const by = ty - uy * tipSize;
  const half = tipSize * .48;
  pathShape(name, [...points.slice(0, -1), [bx + ux, by + uy]], color, width);
  pathShape(name + "箭头", [[tx, ty], [bx - uy * half, by + ux * half],
                           [bx + uy * half, by - ux * half]], null, 0, color, true);
}

function link(from, to, color = C.arrow) {
  const connector = slide.shapes.connect(from, to, {
    kind: "straight", fromSide: "bottom", toSide: "top",
    line: lineStyle(color, 1.6), tail: { type: "triangle", width: "sm", length: "sm" },
  });
  connector.bringToFront();
  return connector;
}

function card(x, y, w, h, title, subtitle, fill, edge, size = 14) {
  const s = box(title, x, y, w, h, fill, edge);
  if (subtitle) {
    label(title + "标题", title, x + 8, y + h * .34, w - 16, size, { bold: true });
    label(title + "说明", subtitle, x + 8, y + h * .72, w - 16, 11, { color: edge });
  } else {
    label(title + "标题", title, x + 8, y + h / 2, w - 16, size, { bold: true });
  }
  return s;
}

function panel(x, w, title) {
  box(title + "阴影", x + 2, 106, w, 826, "#E3EAF1", null, 22);
  box(title + "面板", x, 102, w, 826, C.panel, C.border, 22, 1.55);
  label("Panel heading — " + title, title, x + 24, 134, w - 45, 19, { align: "left", bold: true });
}

function chartAxes(name, x, y, w, h, ticks, yAxis) {
  box(name + "边框", x, y, w, h, "none", C.axis, 0, .85);
  for (let n = 0; n <= 4; n += 1) {
    const px = x + n * w / 4;
    pathShape(name + "时间刻度", [[px, y + h], [px, y + h + 4]], C.axis, .75);
    label(name + "时间刻度值", String(n), px - 15, y + h + 12, 30, 8.5, { color: C.muted });
  }
  for (const [value, ratio] of ticks) {
    const py = y + h * ratio;
    pathShape(name + "纵轴刻度", [[x - 4, py], [x, py]], C.axis, .75);
    label(name + "纵轴刻度值", value, x - 50, py, 44, 8.5, { align: "right", color: C.muted });
  }
  label(name + "横轴", "时间（秒）", x, y + h + 29, w, 8.5, { color: C.muted });
  label(name + "纵轴", yAxis, x - 100, y + h / 2, 92, 8.5, { color: C.muted, rotation: 270 });
}

function waveChart() {
  const x = 109, y = 219, w = 409, h = 151;
  box("波形图底色", x, y, w, h, C.white, null, 0);
  pathShape("零声压参考线", [[x, y + h / 2], [x + w, y + h / 2]], "#A7B7C6", .75);
  const bins = data.waveform.length;
  const commands = data.waveform.flatMap(([low, high], index) => {
    const px = (index + .5) / bins * w;
    return [
      { moveTo: { x: px, y: (data.peak - low) / (2 * data.peak) * h } },
      { lineTo: { x: px, y: (data.peak - high) / (2 * data.peak) * h } },
    ];
  });
  custom("实际 TDMS 声压曲线（原生矢量）", { left: x, top: y, width: w, height: h },
         [w, h], commands, "none", lineStyle(C.orange, .58));
  chartAxes("波形图", x, y, w, h,
            [[data.peak.toFixed(2), 0], ["0.00", .5], [(-data.peak).toFixed(2), 1]], "声压（Pa）");
}

function melChart() {
  const x = 109, y = 599, w = 385, h = 157;
  const mel = data.spectrogram;
  box("时频图底色", x, y, w, h, C.white, null, 0);
  const margin = ((2048 / 48000 - .01) / 2) / 4 * w;
  const logicalWidth = mel.cols * .01 / 4 * w;
  for (const [index, runs] of mel.runs.entries()) {
    if (runs.length === 0) continue;
    const marks = runs.flatMap(([row, start, end]) => [
      { moveTo: { x: start, y: row } }, { lineTo: { x: end, y: row } },
      { lineTo: { x: end, y: row + 1 } }, { lineTo: { x: start, y: row + 1 } }, { close: {} },
    ]);
    custom("时频图色阶 " + (index + 1), { left: x + margin, top: y, width: logicalWidth, height: h },
           [mel.cols, mel.rows], marks, mel.palette[index], none);
  }
  chartAxes("时频图", x, y, w, h, [127, 96, 64, 32, 0].map(n => [String(n), (127.5 - n) / 128]), "Mel 频带");
  const barWidth = 9;
  const shades = [...mel.palette].reverse();
  for (const [i, color] of shades.entries()) {
    box("色条色阶 " + (i + 1), 505, y + i * h / shades.length, barWidth, h / shades.length + .03, color, null, 0);
  }
  box("色条边框", 505, y, barWidth, h, "none", C.axis, 0, .7);
  for (const value of [4, 0, -4]) {
    const py = y + (mel.limit - value) / (mel.limit * 2) * h;
    label("色条刻度", String(value), 518, py, 21, 7.5, { color: C.muted, align: "left" });
  }
}

function leftPanel() {
  panel(40, 515, "声压波形与时频输入");
  label("原始声压波形", "原始声压波形", 68, 181, 211, 13, { bold: true, align: "left" });
  label("原始采样参数", "4 秒 / 48 kHz / 192,000 点", 280, 181, 247, 10, { color: C.muted, align: "right" });
  waveChart();
  arrow("进入时频变换", [[297, 411], [297, 442]]);
  card(68, 444, 459, 69, "STFT、Mel 滤波与 log₁₀",
       "Hann 窗 2,048 点，帧移 480 点", C.blueFill, C.blue);
  arrow("得到时频图", [[297, 516], [297, 547]]);
  label("标准化时频图", "标准化 Log-Mel 时频图", 68, 565, 258, 13, { bold: true, align: "left" });
  label("标准化依据", "使用训练集频带统计量", 329, 565, 198, 9.5, { color: C.muted, align: "right" });
  melChart();
  arrow("整理为 CNN 输入", [[297, 799], [297, 829]]);
  card(68, 831, 459, 63, "CNN 输入  1 × 128 × 396",
       "单通道 × Mel 频带 × 时间帧", C.greenFill, C.green, 13.5);
}

function convCard(y, number, shape) {
  const s = box("卷积块 " + number, 612, y, 470, 98, C.blueFill, C.blue);
  for (const offset of [16, 8, 0]) {
    box("卷积特征图", 635 + offset, y + 29 - offset / 2, 62, 42,
        offset ? "#D6E6FC" : "#B5CEF0", C.blue, 5, 1.15);
  }
  label("卷积块标题", "卷积块 " + number, 727, y + 22, 321, 14, { bold: true, align: "left" });
  label("卷积块构成", "3 × 3 卷积、步幅 2、BN、GELU", 727, y + 48, 321, 10.5,
        { color: C.muted, align: "left" });
  label("卷积输出形状", shape, 727, y + 75, 321, 11.5, { color: C.blue, bold: true, align: "left" });
  return s;
}

function middlePanel() {
  panel(582, 530, "CNN 时频编码");
  const input = card(612, 172, 470, 71, "标准化 Log-Mel", "1 × 128 × 396", C.blueFill, C.blue);
  const conv1 = convCard(278, 1, "32 × 64 × 198");
  const conv2 = convCard(414, 2, "64 × 32 × 99");
  const pool = card(612, 548, 470, 76, "频率均值池化（4 × 1）与展平",
                    "64 × 8 × 99   →   99 × 512", C.blueFill, C.blue);
  const projection = card(612, 661, 470, 73, "逐时间步线性投影",
                          "Linear   512 → 192", C.greenFill, C.green);
  const tokens = box("时间特征序列", 612, 781, 470, 113, "#F1F7F3", C.green, 13);
  for (const [i, token] of ["z₁", "z₂", "z₃", "…", "z₉₉"].entries()) {
    const x = 638 + i * 86;
    box("时间步 " + token, x, 799, 72, 42, C.greenFill, C.green, 7, .95);
    label("时间步标签", token, x, 820, 72, 12.5, { bold: true });
  }
  label("时间序列输出形状", "按时间排序的 99 步序列   99 × 192", 622, 869, 450, 12,
        { color: C.green, bold: true });
  for (const [a, b] of [[input, conv1], [conv1, conv2], [conv2, pool], [pool, projection], [projection, tokens]]) link(a, b);
}

function circle(name, x, y, r, fill) {
  return slide.shapes.add({
    name, geometry: "ellipse", position: { left: x - r, top: y - r, width: 2 * r, height: 2 * r },
    fill, line: lineStyle(C.red, 1.4),
  });
}

function residual(y, layer) {
  const center = y + 58;
  box("Mamba 残差块 " + layer, 1176, y, 539, 118, "#FFF3F6", "#D58A98", 11);
  label("残差层标题", "第 " + layer + " 层残差块", 1240, y + 17, 284, 10.5,
        { color: C.redDark, bold: true, align: "left" });
  const modules = [[1237, 102, "LayerNorm"], [1355, 136, "Mamba", "Selective SSM"],
                   [1507, 91, "Dropout", "0.1"]];
  for (const [x, w, title, sub] of modules) {
    box(title + " 模块", x, center - 21, w, 42, "#F9DDE5", C.red, 7, 1.15);
    label(title + " 标签", title, x, center + (sub ? -7 : 0), w, 10.5, { bold: true });
    if (sub) label(title + " 说明", sub, x, center + 11, w, 8, { color: C.redDark });
  }
  circle("输入 H", 1205, center, 13, C.redFill);
  label("输入 H 标签", "H", 1192, center, 26, 10, { color: C.redDark, bold: true });
  circle("残差相加", 1661, center, 15, C.red);
  label("残差相加标签", "+", 1646, center - .5, 30, 14, { color: C.white, bold: true });
  for (const [start, end] of [[1220, 1234], [1341, 1352], [1493, 1504], [1601, 1643]]) {
    arrow("残差块主路径", [[start, center], [end, center]], C.red, 1.45, 5);
  }
  arrow("残差旁路", [[1205, center + 15], [1205, y + 99], [1661, y + 99], [1661, center + 17]],
        C.arrow, 1.4, 6);
  return center;
}

function rightPanel() {
  panel(1139, 621, "Mamba 时序建模与分类");
  box("Mamba 残差编码器", 1159, 161, 579, 386, C.redFill, C.red, 15);
  label("Mamba 编码器标题", "两层残差 Mamba", 1180, 186, 280, 14.5,
        { color: C.redDark, bold: true, align: "left" });
  label("Mamba 状态空间参数", "d_model = 192，d_state = 16", 1462, 187, 253, 10,
        { color: C.redDark, align: "right" });
  const upper = residual(224, 1);
  const lower = residual(386, 2);
  arrow("连接两层残差块", [[1678, upper], [1701, upper], [1701, 361], [1205, 361], [1205, lower - 16]], C.red, 1.4, 7);
  arrow("从 Mamba 到分类头", [[1678, lower], [1701, lower], [1701, 560], [1453, 560], [1453, 575]],
        C.red, 1.5, 8);

  const norm = card(1207, 577, 492, 44, "LayerNorm   99 × 192", null, C.greenFill, C.green, 12);
  const pool = card(1207, 637, 492, 57, "沿时间轴做均值池化", "99 × 192   →   192", C.greenFill, C.green, 12.5);
  const classifier = card(1207, 710, 492, 59, "二分类头   Dropout + Linear", "192 → 1 logit",
                          C.orangeFill, C.orange, 12.5);
  const score = card(1207, 783, 492, 44, "Sigmoid 得到 NG 分数 p", null, C.orangeFill, C.orange, 12.5);
  for (const [a, b] of [[norm, pool], [pool, classifier], [classifier, score]]) link(a, b);
  arrow("OK 判定路径", [[1453, 829], [1453, 844], [1330, 844], [1330, 852]], C.arrow, 1.4, 6);
  arrow("NG 判定路径", [[1453, 829], [1453, 844], [1574, 844], [1574, 852]], C.arrow, 1.4, 6);
  card(1223, 854, 214, 46, "OK（p < τ）", null, C.greenFill, C.green, 12);
  card(1467, 854, 214, 46, "NG（p ≥ τ）", null, C.redFill, C.red, 12);
  return upper;
}

label("Title", "CNN＋Mamba 电机声学二分类", 40, 48, 1600, 26, { bold: true, align: "left" });
leftPanel();
middlePanel();
const upper = rightPanel();
arrow("时频特征到 CNN", [[528, 862], [568, 862], [568, 207], [608, 207]], C.blue, 2, 10);
arrow("时间序列到 Mamba", [[1083, 822], [1125, 822], [1125, upper], [1189, upper]], C.red, 2, 10);

slide.speakerNotes.text = makeSpeakerNotesParagraphs({
  sources: [
    "波形与 Log-Mel 示例取自 " + data.sample + "，使用固定划分的训练集频带统计量。",
    "模型结构与数据形状取自实验目录中的 run_experiment.py 和 pure_torch_mamba.py。",
  ],
});
const output = await PresentationFile.exportPptx(deck);
await output.save(draftPath);
if (previewPath) {
  const png = await deck.export({ slide, format: "png", scale: 1 });
  await fs.writeFile(previewPath, new Uint8Array(await png.arrayBuffer()));
}

