import argparse
import csv
import itertools
import json
import math
import time
from pathlib import Path

import joblib
import numpy as np
import sklearn
import torch
import torchvision
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn
from torchvision.models import resnet18

import run_experiment as experiment
from verify_and_report import classification_metrics, independently_compute_auc, independently_score


ROOT = experiment.ROOT
REFERENCE_RESULTS = ROOT / "results"
NAMES = {
    "svm_rbf": "RBF-SVM",
    "cnn": "CNN",
    "resnet18": "ResNet-18",
    "cnn_gru": "CNN + GRU",
    "cnn_mamba": "CNN + Mamba",
}
MODES = ("at_validation_threshold", "at_0_5")


class GRUSequence(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(192, 192, num_layers=2, batch_first=True, dropout=0.1)

    def forward(self, sequence):
        output, _ = self.gru(sequence)
        return output


def build_cnn_gru():
    model = experiment.MotorClassifier(use_mamba=False)
    model.temporal = GRUSequence()
    return model


class MonoResNet18(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = resnet18(weights=None, num_classes=1)
        self.net.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        nn.init.kaiming_normal_(self.net.conv1.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, features):
        return self.net(features).squeeze(-1)


def score_svm(model, features):
    probability = np.clip(model.predict_proba(features)[:, 1], 1e-10, 1 - 1e-10)
    return np.log(probability / (1 - probability))


def train_svm(array, partitions, args, fingerprint):
    dest = args.results / "svm_rbf"
    dest.mkdir(parents=True, exist_ok=True)
    data = array[:, 0]
    features = np.concatenate((data.mean(axis=-1), data.std(axis=-1)), axis=1).astype(np.float64)
    lengths = [len(partitions[name]) for name in experiment.SPLITS]
    x_train, x_val, x_test = np.split(features, np.cumsum(lengths[:-1]))
    labels = [np.array([row["label"] for row in partitions[name]]) for name in experiment.SPLITS]
    y_train, y_val, y_test = labels
    trials = []
    begin = time.perf_counter()
    best = None
    for c, gamma_factor in itertools.product((0.3, 1.0, 3.0, 10.0), (0.25, 1.0, 4.0)):
        gamma = gamma_factor / features.shape[1]
        pipeline = make_pipeline(StandardScaler(), SVC(C=c, gamma=gamma, kernel="rbf",
                                                       probability=True, random_state=args.seed))
        pipeline.fit(x_train, y_train)
        val_score = score_svm(pipeline, x_val)
        cutoff = experiment.operating_threshold(val_score, y_val)
        metrics = experiment.binary_metrics(val_score, y_val, cutoff)
        auc = experiment.roc_auc(val_score, y_val)
        rank = (metrics["ng_recall"], auc, -metrics["ok_false_positive_rate"], -c, -gamma_factor)
        trials.append({
            "C": c, "gamma_factor": gamma_factor, "gamma": gamma,
            "validation_auc": auc, "validation_ng_recall": metrics["ng_recall"],
            "validation_ok_fpr": metrics["ok_false_positive_rate"],
        })
        if best is None or rank > best[0]:
            best = (rank, pipeline, val_score, cutoff, trials[-1])
    _, pipeline, val_score, cutoff, selected = best
    duration = time.perf_counter() - begin
    test_score = score_svm(pipeline, x_test)
    test_at_zero = experiment.binary_metrics(test_score, y_test, 0)
    prediction_rows = []
    for split, scores, targets in (("validation", val_score, y_val), ("test", test_score, y_test)):
        for item, score, label in zip(partitions[split], scores, targets, strict=True):
            prediction_rows.append({
                "split": split, "file": item["path"], "label": int(label),
                "ng_logit": float(score), "ng_probability": experiment.probability(score),
                "prediction_at_0_5": int(score >= 0.0), "prediction_at_val_threshold": int(score >= cutoff),
            })
    experiment.csv_write(dest / "tuning.csv", trials)
    experiment.csv_write(dest / "predictions.csv", prediction_rows)
    joblib.dump({"model": pipeline, "manifest_sha256": fingerprint,
                 "features": "mean and population standard deviation of each of 128 Log-Mel bands",
                 "validation_probability_threshold": experiment.probability(cutoff)}, dest / "best.joblib")
    result = {
        "variant": "svm_rbf", "selected_hyperparameters": selected, "feature_count": int(features.shape[1]),
        "manifest_sha256": fingerprint, "training_seconds": duration,
        "validation": {
            "roc_auc": experiment.roc_auc(val_score, y_val),
            "operating_threshold_logit": cutoff,
            "operating_threshold_probability": experiment.probability(cutoff),
            "at_validation_threshold": experiment.binary_metrics(val_score, y_val, cutoff),
        },
        "test": {
            "roc_auc": experiment.roc_auc(test_score, y_test),
            "loss": float(log_loss(y_test, pipeline.predict_proba(x_test))),
            "at_0_5": test_at_zero,
            "at_validation_threshold": experiment.binary_metrics(test_score, y_test, cutoff),
        },
    }
    experiment.write_json(dest / "metrics.json", result)
    print(f"RBF-SVM complete in {duration:.2f}s, C={selected['C']}, gamma={selected['gamma']:.6g}", flush=True)
    return result


def verify_predictions(directory, result, partitions):
    with (directory / "predictions.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for split in ("validation", "test"):
        actual = [row for row in rows if row["split"] == split]
        expected = [(item["path"], str(item["label"])) for item in partitions[split]]
        if [(row["file"], row["label"]) for row in actual] != expected:
            raise ValueError(f"{result['variant']} {split} differs from the frozen split")
        metrics = result[split]
        if not math.isclose(independently_compute_auc(actual), metrics["roc_auc"], abs_tol=1e-12):
            raise ValueError(f"{result['variant']} {split} has inconsistent ROC-AUC")
        modes = {"at_validation_threshold": ("prediction_at_val_threshold",
                 result["validation"]["operating_threshold_logit"])}
        if split == "test":
            modes["at_0_5"] = ("prediction_at_0_5", 0.0)
        for mode, (key, cutoff) in modes.items():
            if independently_score(actual, key) != metrics[mode]["confusion"]:
                raise ValueError(f"{result['variant']} {split} has an inconsistent confusion matrix")
            if any(int(row[key]) != int(float(row["ng_logit"]) >= cutoff) for row in actual):
                raise ValueError(f"{result['variant']} {split} has inconsistent predictions for its threshold")
    val_fpr = result["validation"]["at_validation_threshold"]["ok_false_positive_rate"]
    if val_fpr > experiment.EVAL_FPR:
        raise ValueError(f"{result['variant']} exceeded the validation OK false-positive cap")


def report(result_map, partitions, args, fingerprint):
    old_config = json.loads((REFERENCE_RESULTS / "config.json").read_text(encoding="utf-8"))
    if old_config["manifest_sha256"] != fingerprint:
        raise ValueError("The two original models did not use the same frozen split")
    models = {}
    for name in NAMES:
        if name in result_map:
            result = result_map[name]
            path = args.results / name
        else:
            path = REFERENCE_RESULTS / name
            result = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
        verify_predictions(path, result, partitions)
        models[name] = {
            "test_roc_auc": result["test"]["roc_auc"],
            "validation_roc_auc": result["validation"]["roc_auc"],
            "training_seconds": result["training_seconds"],
            "parameters": result.get("parameters"),
            "best_epoch": result.get("best_epoch"),
            **{mode: classification_metrics(result, mode) for mode in MODES},
        }
    comparison = {"manifest_sha256": fingerprint, "test_count": len(partitions["test"]), "models": models}
    experiment.write_json(args.results / "comparison.json", comparison)
    lines = [
        "电机声学二分类基线对比",
        "",
        "使用 seed 42 的固定划分。训练 902 条，验证 193 条，测试 194 条（OK 104 条，NG 90 条）。",
        "全部模型以 4 秒、48 kHz 的 Log-Mel 为输入来源。SVM 使用 128 个频带的时间均值和标准差，"
        "共 256 个特征，其余模型保留完整时频图。",
        "CNN 与 CNN + Mamba 使用第一组实验的权重和逐条预测。CNN + GRU 沿用相同的前端和池化头，"
        "用两层 192 维单向 GRU 做时序建模。ResNet-18 改成单通道输入和二分类输出，从随机初始化训练。",
        "新增神经网络沿用第一组的 AdamW、学习率 0.0003、批量 32、最多 25 轮及验证损失选权重的规则。"
        "SVM 从 12 组预设参数里按验证集表现选取最优组合。",
        "",
    ]
    for mode, description in zip(MODES, ("主结果采用各模型在验证集选出的阈值，OK 误报率上限为 5%。",
                                            "补充对比采用统一的 0.5 概率阈值。"), strict=True):
        lines += [description, "模型 | 总体 Accuracy | Macro Precision | Macro Recall | Macro F1 | 测试 ROC-AUC"]
        for name, model in models.items():
            metrics = model[mode]
            macro = metrics["macro_average"]
            lines.append(f"{NAMES[name]} | {metrics['accuracy']:.2%} | {macro['precision']:.2%} | "
                         f"{macro['recall']:.2%} | {macro['f1']:.2%} | {model['test_roc_auc']:.5f}")
        lines += ["", "模型 | 类别 | Precision | Recall | F1 | 判对数"]
        for name, model in models.items():
            for label, values in model[mode]["per_class"].items():
                lines.append(f"{NAMES[name]} | {label} | {values['precision']:.2%} | {values['recall']:.2%} | "
                             f"{values['f1']:.2%} | {values['correct']}/{values['support']}")
        lines.append("")
    lines += [
        "所有验证和测试预测已与固定清单核对，阈值、混淆矩阵及 ROC-AUC 已独立复算。",
        "表格反映单一固定划分和单个训练种子的结果。SVM 保存参数搜索记录，其余新增模型保存逐轮训练记录。",
    ]
    path = args.results / "基线对比报告.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    print("\n".join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=experiment.DEFAULT_AUDIO)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "电机数据集划分_seed42.json")
    parser.add_argument("--results", type=Path, default=REFERENCE_RESULTS / "baseline_comparison")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    args.seed, args.batch, args.epochs, args.patience, args.lr = 42, 32, 25, 6, 3e-4
    args.results.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    experiment.configure(args.seed, device)
    manifest, fingerprint = experiment.read_split(args.manifest)
    partitions = manifest["splits"]
    data = [record for name in experiment.SPLITS for record in partitions[name]]
    lengths = [len(partitions[name]) for name in experiment.SPLITS]
    array = experiment.prepare_features(data, args.source, fingerprint, ROOT / "data", device, False)
    config = {
        "manifest_sha256": fingerprint, "split_counts": manifest["counts"], "training_seed": args.seed,
        "input_shape": list(experiment.INPUT_SHAPE),
        "feature_config": experiment.FEATURE_CONFIG,
        "epochs": args.epochs, "early_stopping_patience": args.patience, "batch_size": args.batch,
        "optimizer": "AdamW", "learning_rate": args.lr, "weight_decay": 0.01,
        "neural_normalization": "Train-only per-Mel-band mean and standard deviation",
        "checkpoint_metric": "Lowest validation binary cross-entropy; min. improvement 1e-5",
        "validation_ok_fpr_cap": experiment.EVAL_FPR, "device": str(device),
        "torch_version": str(torch.__version__), "torchvision_version": str(torchvision.__version__),
        "sklearn_version": str(sklearn.__version__),
    }
    experiment.write_json(args.results / "config.json", config)
    results = {"svm_rbf": train_svm(array, partitions, args, fingerprint)}
    sets, targets, mean, std = experiment.prepare_tensors(array, data, lengths, device)
    for name, constructor in (("cnn_gru", build_cnn_gru), ("resnet18", MonoResNet18)):
        results[name] = experiment.train_model(name, sets, targets, partitions, (mean, std), args,
                                               config, fingerprint, model_factory=constructor)
    report(results, partitions, args, fingerprint)


if __name__ == "__main__":
    main()

