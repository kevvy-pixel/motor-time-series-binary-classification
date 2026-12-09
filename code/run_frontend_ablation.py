import argparse
import csv
import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torchaudio
from torch import nn

import run_experiment as exp
from run_baselines import verify_predictions
from verify_and_report import classification_metrics


OUTPUT = exp.ROOT / "results"
NAMES = {"cnn_mamba": "CNN＋Mamba", "logmel_mamba": "Log-Mel＋Mamba", "raw_mamba": "Raw Audio＋Mamba"}
RAW_LENGTH = 192000
RAW_WINDOW, RAW_HOP = 3840, 1920
STEPS, WIDTH = 99, 192
WAVEFORM_KEYS = ("waveform_mean", "waveform_std")
MODES = ("at_validation_threshold", "at_0_5")


class LogMelSequenceClassifier(exp.MotorClassifier):
    def __init__(self):
        super().__init__(use_mamba=True)
        self.encoder = nn.Identity()

    def encode(self, x):
        groups = x[:, 0].transpose(1, 2).reshape(len(x), STEPS, 4 * exp.INPUT_SHAPE[1])
        return self.project(groups)


class RawSequenceClassifier(exp.MotorClassifier):
    def __init__(self):
        super().__init__(use_mamba=True)
        self.encoder = nn.Identity()
        self.project = nn.Linear(RAW_WINDOW, WIDTH)

    def encode(self, x):
        return self.project(x.unfold(-1, RAW_WINDOW, RAW_HOP))


def make_reference_model():
    return exp.MotorClassifier(use_mamba=True)


FACTORIES = {
    "cnn_mamba": make_reference_model,
    "logmel_mamba": LogMelSequenceClassifier,
    "raw_mamba": RawSequenceClassifier,
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify_initialization(seed, device, mel):
    reference = None
    for name, factory in FACTORIES.items():
        exp.configure(seed, device)
        model = factory().to(device).eval()
        shared = {k: v.cpu() for k, v in model.state_dict().items()
                  if k.startswith(("norm.", "head.", "temporal."))}
        if reference is None:
            reference = shared
        elif not all(torch.equal(v, shared[k]) for k, v in reference.items()):
            raise ValueError("The Mamba and classifier must begin with the same weights")
        example = torch.zeros(1, RAW_LENGTH, device=device) if name == "raw_mamba" else mel
        with torch.inference_mode():
            shape = tuple(model.encode(example).shape)
        if shape != (1, STEPS, WIDTH):
            raise ValueError(f"Invalid encoded sequence for {name}: {shape}")
        print(f"{NAMES[name]} token shape {shape}", flush=True)


def prepare_waveforms(source, records, sizes, device):
    raw = np.empty((len(records), RAW_LENGTH), dtype=np.float32)
    for index, rec in enumerate(records):
        raw[index] = exp.read_audio(source, rec)
    waves = torch.from_numpy(raw).to(device)
    std, mean = torch.std_mean(waves[:sizes[0]], correction=0)
    std = std.clamp_min(exp.STDEV_FLOOR)
    first_test = sizes[0] + sizes[1]
    bench_raw = waves[first_test:first_test + 32].clone()
    waves.sub_(mean).div_(std)
    targets = torch.tensor([r["label"] for r in records], dtype=torch.float32, device=device)
    print(f"Verified {len(records)} waveforms. Training mean={mean.item():.7g} Pa, "
          f"std={std.item():.7g} Pa", flush=True)
    return waves.split(sizes), targets.split(sizes), (mean.cpu(), std.cpu()), bench_raw


def verify_reference_settings(reference, args, fingerprint):
    expected = {
        "manifest_sha256": fingerprint, "training_seed": args.seed, "batch_size": args.batch,
        "max_epochs": args.epochs, "early_stopping_patience": args.patience, "learning_rate": args.lr,
        "features": exp.FEATURE_CONFIG, "model_sequence": [STEPS, WIDTH],
        "mamba_depth": 2, "mamba_state_size": 16, "validation_ok_fpr_cap": exp.EVAL_FPR,
    }
    for key, value in expected.items():
        if reference.get(key) != value:
            raise ValueError(f"Reference setting differs for {key}")
    return expected


def model_directory(name, results):
    return (OUTPUT if name == "cnn_mamba" else results) / name


def verify_replay(directory, records, threshold, scores):
    with (directory / "predictions.csv").open(encoding="utf-8-sig", newline="") as handle:
        expected = [r for r in csv.DictReader(handle) if r["split"] == "test"][:len(records)]
    if [(r["file"], r["label"]) for r in expected] != [(r["path"], str(r["label"])) for r in records]:
        raise ValueError(f"{directory.name} replay refers to different records")
    restored = scores.cpu().tolist()
    difference = max(abs(v - float(row["ng_logit"])) for v, row in zip(restored, expected, strict=True))
    if difference > 0.003:
        raise ValueError(f"{directory.name} checkpoint replay differs by {difference:.6g}")
    if [int(v >= threshold) for v in restored] != [int(row["prediction_at_val_threshold"]) for row in expected]:
        raise ValueError(f"{directory.name} checkpoint replay changes a decision")


@torch.inference_mode()
def benchmark(raw, results, metrics, test_records, fingerprint):
    device = raw.device
    transform = torchaudio.transforms.MelSpectrogram(**exp.FEATURE_CONFIG).to(device)
    timing = {}

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for name, factory in FACTORIES.items():
        directory = model_directory(name, results)
        checkpoint = torch.load(directory / "best.pt", map_location=device, weights_only=True)
        if checkpoint["manifest_sha256"] != fingerprint:
            raise ValueError(f"Invalid checkpoint split for {name}")
        model = factory().to(device).eval()
        model.load_state_dict(checkpoint["model"])
        waveform_input = name == "raw_mamba"
        if waveform_input:
            mean, std = (checkpoint[key] for key in WAVEFORM_KEYS)
        else:
            mean, std = (checkpoint[key][None, None, :, None] for key in ("mel_mean", "mel_std"))

        def infer():
            x = raw if waveform_input else transform(raw).clamp_min(exp.LOG_FLOOR).log10().unsqueeze(1)
            return model((x - mean) / std)

        cutoff = metrics[name]["validation"]["operating_threshold_logit"]
        verify_replay(directory, test_records, cutoff, infer())
        for _ in range(3):
            infer()
        durations = []
        for _ in range(12):
            synchronize()
            start = time.perf_counter()
            infer()
            synchronize()
            durations.append((time.perf_counter() - start) * 1000)
        timing[name] = {"median_batch_ms": statistics.median(durations), "batch_size": len(raw)}
        print(f"{NAMES[name]} inference {timing[name]['median_batch_ms']:.2f} ms / {len(raw)} clips", flush=True)
    return timing


def table(header, rows):
    entries = [header, ["---"] + ["---:"] * (len(header) - 1), *rows]
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in entries)


def pct(value):
    return f"{value:.2%}"


def report(args, config, scaler, metrics, timing, partitions):
    models = {}
    for name in NAMES:
        entry = metrics[name]
        verify_predictions(model_directory(name, args.results), entry, partitions)
        models[name] = {
            "parameters": entry["parameters"],
            "best_epoch": entry["best_epoch"],
            "epochs_ran": entry["epochs_ran"],
            "training_seconds": entry["training_seconds"],
            "test_roc_auc": entry["test"]["roc_auc"],
            "inference": timing[name],
            **{mode: classification_metrics(entry, mode) for mode in MODES},
        }
    exp.write_json(args.results / "comparison.json", {
        "config": config, "test_count": len(partitions["test"]),
        "raw_waveform_train_statistics": {"mean_pa": scaler[0].item(), "std_pa": scaler[1].item()},
        "models": models,
    })
    lines = [
        "# CNN＋Mamba 前端消融实验", "",
        "固定 seed 42 划分和训练种子，使用同一批 194 条测试录音（104 OK，90 NG）。"
        "三组共用两层 Mamba 和分类头，输入序列都是 `99 × 192`。CNN＋Mamba 复用原实验权重。",
        "",
        "- **Log-Mel＋Mamba** 沿用同一张 `128 × 396` 的 Log-Mel 图。每 4 帧拼成 512 维，"
        "再经 `Linear(512,192)` 投影。",
        "- **Raw Audio＋Mamba** 直接读 48 kHz 波形，统一使用训练集全局均值和标准差。"
        "用 80 ms 窗、40 ms 步长得到 99 块，再经 `Linear(3840,192)` 投影。",
        "",
    ]
    for mode, title in zip(MODES, ("各自在验证集选定的阈值", "统一 0.5 阈值"), strict=True):
        overall, per_class = [], []
        for name, model in models.items():
            v = model[mode]
            macro = v["macro_average"]
            overall.append([
                NAMES[name], pct(v["accuracy"]), pct(macro["precision"]), pct(macro["recall"]),
                pct(macro["f1"]), f"{model['test_roc_auc']:.5f}",
                f"{v['confusion']['fp']}/{v['per_class']['OK']['support']}",
            ])
            for label, item in v["per_class"].items():
                per_class.append([
                    NAMES[name], label, pct(item["recall"]), pct(item["precision"]), pct(item["f1"]),
                    f"{item['correct']}/{item['support']}",
                ])
        lines += [
            "## " + title, "",
            table(["模型", "总体 Accuracy", "Macro Precision", "Macro Recall", "Macro F1",
                   "ROC-AUC", "OK 误报"], overall), "",
            table(["模型", "类别", "本类判对率（Recall）", "Precision", "F1", "判对数"], per_class), "",
        ]
    lines += [
        "## 参数量与耗时", "",
        table(["模型", "参数量", "最佳轮／实跑轮", "训练与验证累计秒数", "推理每 32 条中位耗时 ms"], [
            [NAMES[name], f"{m['parameters']:,}", f"{m['best_epoch']}/{m['epochs_ran']}",
             f"{m['training_seconds']:.1f}", f"{m['inference']['median_batch_ms']:.2f}"]
            for name, m in models.items()
        ]), "",
        "推理计时从设备上的原始波形开始，包含各组预处理和模型计算，共 3 次预热和 12 次计时。"
        "计时起点设为波形已进入计算设备。CNN＋Mamba 的训练耗时沿用原训练记录。",
        "",
        "## 复现与结果范围", "",
        "逐条预测、逐轮记录与权重保存在各模型目录。主表阈值由验证集选择，OK 误报上限为 5%，"
        "在约束下优先最大化 NG 召回率。所有预测与固定清单核对，并从逐条结果复算分类指标。",
        "",
        "Log-Mel 组对比现有 CNN 前端与分组线性投影。波形组同时改变输入表示和投影参数量，"
        "结果对应本实验的 80 ms 分块设置。本轮使用一个训练种子。",
        "",
    ]
    (args.results / "CNN-Mamba前端消融实验报告.md").write_text("\n".join(lines), encoding="utf-8")
    for name, model in models.items():
        m = model["at_validation_threshold"]
        print(f"{NAMES[name]} test accuracy={pct(m['accuracy'])}, macro F1={pct(m['macro_average']['f1'])}, "
              f"NG recall={pct(m['per_class']['NG']['recall'])}, confusion={m['confusion']}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=exp.DEFAULT_AUDIO)
    parser.add_argument("--results", type=Path, default=OUTPUT / "frontend_ablation")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    args.seed, args.batch, args.epochs, args.patience, args.lr = 42, 32, 25, 6, 3e-4
    args.results.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    original_config = OUTPUT / "config.json"
    manifest, fingerprint = exp.read_split(exp.ROOT / "data" / "电机数据集划分_seed42.json")
    protocol = verify_reference_settings(read_json(original_config), args, fingerprint)
    config = {
        **protocol, "reference_config_sha256": hashlib.sha256(original_config.read_bytes()).hexdigest(),
        "optimizer": "AdamW", "weight_decay": 0.01, "checkpoint_metric": "Lowest validation BCE; min improvement 1e-5",
        "logmel_linear": {"frames_per_token": 4, "projection": [512, WIDTH]},
        "raw_linear": {"sampling_rate": 48000, "window": RAW_WINDOW, "hop": RAW_HOP,
                       "projection": [RAW_WINDOW, WIDTH], "scaling": "Training-only global mean and population std"},
        "torch_version": str(torch.__version__), "torchaudio_version": str(torchaudio.__version__),
        "device": str(device),
    }
    exp.write_json(args.results / "config.json", config)
    partitions = manifest["splits"]
    records = [row for name in exp.SPLITS for row in partitions[name]]
    sizes = [len(partitions[name]) for name in exp.SPLITS]
    results = {"cnn_mamba": read_json(OUTPUT / "cnn_mamba" / "metrics.json")}

    exp.configure(args.seed, device)
    feature_array = exp.prepare_features(records, args.source, fingerprint, exp.ROOT / "data", device, False)
    sets, targets, mean, std = exp.prepare_tensors(feature_array, records, sizes, device)
    verify_initialization(args.seed, device, sets[0][:1])
    results["logmel_mamba"] = exp.train_model("logmel_mamba", sets, targets, partitions, (mean, std), args,
                                             config, fingerprint, model_factory=LogMelSequenceClassifier)
    del sets, targets, feature_array
    if device.type == "cuda":
        torch.cuda.empty_cache()

    sets, targets, scaler, bench_raw = prepare_waveforms(args.source, records, sizes, device)
    results["raw_mamba"] = exp.train_model("raw_mamba", sets, targets, partitions, scaler, args,
                                          config, fingerprint, model_factory=RawSequenceClassifier,
                                          normalizer_keys=WAVEFORM_KEYS)
    del sets, targets
    if device.type == "cuda":
        torch.cuda.empty_cache()
    timing = benchmark(bench_raw, args.results, results, partitions["test"][:len(bench_raw)], fingerprint)
    report(args, config, scaler, results, timing, partitions)


if __name__ == "__main__":
    main()

