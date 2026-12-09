import csv
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODELS = {"cnn": "CNN", "cnn_mamba": "CNN + Mamba"}


def read_metrics_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def independently_score(rows, pred_key):
    counts = {"tn": 0, "fp": 0, "fn": 0, "tp": 0}
    for row in rows:
        label = int(row["label"])
        predicted = int(row[pred_key])
        counts[("tn", "fp", "fn", "tp")[2 * label + predicted]] += 1
    return counts


def independently_compute_auc(rows):
    positive = [float(r["ng_logit"]) for r in rows if r["label"] == "1"]
    negative = [float(r["ng_logit"]) for r in rows if r["label"] == "0"]
    wins = sum(1 if p > n else 0.5 if p == n else 0 for p in positive for n in negative)
    return wins / (len(positive) * len(negative))


def verify():
    manifest_path = ROOT / "data" / "电机数据集划分_seed42.json"
    manifest = read_metrics_file(manifest_path)
    summary = read_metrics_file(RESULTS / "summary.json")
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != summary["config"]["manifest_sha256"]:
        raise ValueError("The results do not reference the frozen manifest")

    test_by_model = {}
    for model in summary["models"]:
        name = model["variant"]
        if read_metrics_file(RESULTS / name / "metrics.json") != model:
            raise ValueError(f"Summary entries do not match per-model metrics for {name}")
        for required in ("history.csv", "best.pt", "latest.pt"):
            if (RESULTS / name / required).stat().st_size == 0:
                raise ValueError(f"Empty result file: {name}/{required}")
        with (RESULTS / name / "predictions.csv").open(encoding="utf-8-sig", newline="") as handle:
            predictions = list(csv.DictReader(handle))
        for split in ("validation", "test"):
            actual = [row for row in predictions if row["split"] == split]
            expected = [(record["path"], str(record["label"])) for record in manifest["splits"][split]]
            if [(row["file"], row["label"]) for row in actual] != expected:
                raise ValueError(f"Prediction rows do not match the manifest for {name}/{split}")
            metrics = model[split]
            if not math.isclose(independently_compute_auc(actual), metrics["roc_auc"], abs_tol=1e-12):
                raise ValueError(f"ROC-AUC mismatch for {name}/{split}")
            checks = {"at_validation_threshold": "prediction_at_val_threshold"}
            if split == "test":
                checks["at_0_5"] = "prediction_at_0_5"
                test_by_model[name] = actual
            for mode, key in checks.items():
                if independently_score(actual, key) != metrics[mode]["confusion"]:
                    raise ValueError(f"Confusion matrix mismatch for {name}/{split}/{mode}")
                cutoff = 0.0 if mode == "at_0_5" else model["validation"]["operating_threshold_logit"]
                if any(int(row[key]) != int(float(row["ng_logit"]) >= cutoff) for row in actual):
                    raise ValueError(f"Prediction does not match its cutoff for {name}/{split}/{mode}")
        val_fpr = model["validation"]["at_validation_threshold"]["ok_false_positive_rate"]
        if val_fpr > summary["config"]["validation_ok_fpr_cap"]:
            raise ValueError(f"Validation false positives exceed the configured cap for {name}")
    return summary, test_by_model


def class_metrics(tp, fp, fn):
    support = tp + fn
    return {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / support if support else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "correct": tp,
        "support": support,
    }


def classification_metrics(model, mode):
    metrics = model["test"][mode]
    c = metrics["confusion"]
    per_class = {
        "OK": class_metrics(c["tn"], c["fn"], c["fp"]),
        "NG": class_metrics(c["tp"], c["fp"], c["fn"]),
    }
    total = sum(c.values())
    macro = {key: sum(row[key] for row in per_class.values()) / len(per_class)
             for key in ("precision", "recall", "f1")}
    weighted = {key: sum(row[key] * row["support"] for row in per_class.values()) / total
                for key in ("precision", "recall", "f1")}
    if not (math.isclose(weighted["recall"], metrics["accuracy"])
            and math.isclose(per_class["NG"]["recall"], metrics["ng_recall"])
            and math.isclose(per_class["NG"]["f1"], metrics["f1_ng"])
            and math.isclose(1 - per_class["OK"]["recall"], metrics["ok_false_positive_rate"])):
        raise ValueError(f"Class metrics disagree with the verified overall metrics for {model['variant']}/{mode}")
    return {
        "threshold_probability": 0.5 if mode == "at_0_5"
        else model["validation"]["operating_threshold_probability"],
        "accuracy": metrics["accuracy"],
        "per_class": per_class,
        "macro_average": macro,
        "weighted_average": weighted,
        "confusion": c,
    }


def format_classification(models, mode):
    lines = ["模型 / 类别     Precision    Recall（本类判对率）    F1        判对数"]
    for name, model in models.items():
        result = model[mode]
        for label, row in result["per_class"].items():
            lines.append(f"{MODELS[name]} / {label}    {row['precision']:.2%}    {row['recall']:.2%}    "
                         f"{row['f1']:.2%}    {row['correct']}/{row['support']}")
    lines += ["", "模型            总体 Accuracy    Macro Precision    Macro Recall    Macro F1"]
    for name, model in models.items():
        result = model[mode]
        macro = result["macro_average"]
        lines.append(f"{MODELS[name]}    {result['accuracy']:.2%}    {macro['precision']:.2%}    "
                     f"{macro['recall']:.2%}    {macro['f1']:.2%}")
    return lines


def report(summary, predictions):
    config = summary["config"]
    modes = ("at_validation_threshold", "at_0_5")
    models = {
        model["variant"]: {"roc_auc": model["test"]["roc_auc"],
                           **{mode: classification_metrics(model, mode) for mode in modes}}
        for model in summary["models"]
    }
    classification_path = RESULTS / "classification_report.json"
    temporary = classification_path.with_suffix(".tmp")
    temporary.write_text(json.dumps({
        "manifest_sha256": config["manifest_sha256"], "split": "test", "models": models,
    }, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(classification_path)
    lines = [
        "电机声学二分类第一组对照实验",
        "",
        "一条 4 秒、48 kHz 的 TDMS 录音作为一个样本。",
        "输入为 1 × 128 × 396 的 Log-Mel 图，频带标准化统计量只用训练集计算。",
        "两组使用相同的二维 CNN 前端、输入数据和划分，Mamba 组在平均池化前增加两层 Mamba。",
        "数据划分为训练 902 条、验证 193 条、测试 194 条。测试集包含 104 条 OK 和 90 条 NG。",
        f"训练为 1 个随机种子（{config['training_seed']}），AdamW，批量 {config['batch_size']}，"
        f"学习率 {config['learning_rate']}，最多 {config['max_epochs']} 轮。",
        "按验证集损失选最佳轮次。下表为这份固定测试集上的结果。",
        "",
        "分类型指标与总体指标",
        "Recall 是实际属于这一类的录音中判对的比例。Precision 是判为这一类的录音中确实属于这一类的比例。",
        "F1 综合 Precision 和 Recall。总体 Accuracy 是所有录音的判对比例。",
        "Macro 是 OK 与 NG 指标各占一半的平均值。JSON 还记录了按类别样本数加权的平均值。",
    ]
    lines += ["", "主结果采用验证集选定的阈值（验证集 OK 误报率不超过 5%）",
              *format_classification(models, "at_validation_threshold")]
    lines += ["", "两组均使用 0.5 概率阈值", *format_classification(models, "at_0_5")]
    lines += [
        "", "排序效果与训练耗时",
        "ROC-AUC 衡量 NG 分数的排序能力。测试集随机配对一条 NG 和一条 OK，"
        "统计 NG 得分更高的比例，同分算半次。它不依赖某个特定的判定阈值。",
    ]
    for model in summary["models"]:
        lines.append(f"{MODELS[model['variant']]}  ROC-AUC {model['test']['roc_auc']:.5f}  "
                     f"最佳轮次 {model['best_epoch']}/{model['epochs_ran']}  "
                     f"训练与验证累计 {model['training_seconds']:.1f} 秒  参数 {model['parameters']:,}")
    lines += ["", "每组的验证集阈值及其误报率"]
    for model in summary["models"]:
        v = model["validation"]
        lines.append(f"{MODELS[model['variant']]}  NG 概率阈值 {v['operating_threshold_probability']:.6f}  "
                     f"验证集 OK 误报率 {v['at_validation_threshold']['ok_false_positive_rate']:.2%}")
    a, b = (predictions[name] for name in MODELS)
    for metric, title in (("prediction_at_0_5", "阈值 0.5"), ("prediction_at_val_threshold", "验证集选阈值")):
        better = sum(i[metric] != i["label"] and j[metric] == j["label"] for i, j in zip(a, b, strict=True))
        worse = sum(i[metric] == i["label"] and j[metric] != j["label"] for i, j in zip(a, b, strict=True))
        lines.append(f"{title}下，加入 Mamba 后有 {better} 条由错变对，{worse} 条由对变错。")
    lines += [
        "", "代码和产物",
        "code\\run_experiment.py 为训练入口，code\\运行实验.ps1 调用本地实验环境。",
        "results\\config.json 和 results\\summary.json 记录训练配置及最终指标。",
        "results\\classification_report.json 保存两种阈值下的各类别和总体指标。",
        "每组的 best.pt 保存最佳权重及频带标准化参数。history.csv 和 predictions.csv 保存逐轮记录及逐条预测。",
        "逐条预测已与固定划分核对，ROC-AUC 和混淆矩阵已独立复算。",
    ]
    target = RESULTS / "实验报告.txt"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    print("\n".join(lines))


if __name__ == "__main__":
    report(*verify())

