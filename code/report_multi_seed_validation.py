import argparse
import statistics
from pathlib import Path

import run_experiment as exp
from probe_duration_noise import run_probe
from run_baselines import verify_predictions
from run_multi_seed_validation import CAMPAIGN, MODEL_NAMES, NEW_SEEDS, OUTPUT, read_json, reference_directory
from verify_and_report import classification_metrics


SEEDS = (42, *NEW_SEEDS)
MODES = ("at_validation_threshold", "at_0_5")
SCORES = ("precision", "recall", "f1")


def spread(values):
    return {"mean": statistics.mean(values), "sample_std": statistics.stdev(values)}


def fmt(aggregate, *, percentage=True, digits=2):
    scale = 100 if percentage else 1
    suffix = "%" if percentage else ""
    return f"{aggregate['mean'] * scale:.{digits}f}{suffix} ± {aggregate['sample_std'] * scale:.{digits}f}{suffix}"


def table(head, rows):
    rules = ["---"] + ["---:"] * (len(head) - 1)
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in [head, rules, *rows])


def collect(campaign, partitions, fingerprint):
    result = {}
    for seed in SEEDS:
        if seed != 42:
            settings = read_json(campaign / f"seed_{seed}" / "config.json")
            if settings["manifest_sha256"] != fingerprint or settings["training_seed"] != seed:
                raise ValueError(f"Inconsistent results for seed {seed}")
        collected = {}
        for name in MODEL_NAMES:
            dest = reference_directory(name) if seed == 42 else campaign / f"seed_{seed}" / name
            entry = read_json(dest / "metrics.json")
            verify_predictions(dest, entry, partitions)
            collected[name] = {
                "test_roc_auc": entry["test"]["roc_auc"],
                "threshold_probability": entry["validation"]["operating_threshold_probability"],
                "validation_ok_fpr": entry["validation"]["at_validation_threshold"]["ok_false_positive_rate"],
                "best_epoch": entry.get("best_epoch"),
                "training_seconds": entry["training_seconds"],
                **{mode: classification_metrics(entry, mode) for mode in MODES},
            }
        result[seed] = collected
    return result


def aggregate(results, mode):
    combined = {}
    for name in MODEL_NAMES:
        entries = [results[seed][name] for seed in SEEDS]
        selected = [m[mode] for m in entries]
        combined[name] = {
            "accuracy": spread([s["accuracy"] for s in selected]),
            "roc_auc": spread([m["test_roc_auc"] for m in entries]),
            "misses": spread([s["confusion"]["fn"] for s in selected]),
            "overkills": spread([s["confusion"]["fp"] for s in selected]),
            "macro": {key: spread([s["macro_average"][key] for s in selected]) for key in SCORES},
            "per_class": {
                label: {key: spread([s["per_class"][label][key] for s in selected]) for key in SCORES}
                for label in ("OK", "NG")
            },
        }
    return combined


def deltas(results, mode):
    pairs = {}
    for model in ("cnn", "cnn_gru", "logmel_mamba", "raw_mamba", "resnet18", "svm_rbf"):
        differences = {
            seed: results[seed]["cnn_mamba"][mode]["macro_average"]["f1"]
            - results[seed][model][mode]["macro_average"]["f1"]
            for seed in SEEDS
        }
        pairs[model] = dict(by_seed=differences, spread=spread(list(differences.values())),
                            wins=sum(v > 1e-12 for v in differences.values()))
    return pairs


def write_csv(campaign, results):
    rows = []
    for seed in SEEDS:
        for name, trained in results[seed].items():
            for mode in MODES:
                r = trained[mode]
                for label, metrics in r["per_class"].items():
                    rows.append({
                        "seed": seed, "model": name, "policy": mode, "class": label,
                        "precision": metrics["precision"], "recall": metrics["recall"], "f1": metrics["f1"],
                        "correct": metrics["correct"], "support": metrics["support"],
                        "overall_accuracy": r["accuracy"], "macro_f1": r["macro_average"]["f1"],
                        "roc_auc": trained["test_roc_auc"], "ng_missed": r["confusion"]["fn"],
                        "ok_overkill": r["confusion"]["fp"],
                    })
    exp.csv_write(campaign / "classification_all_seeds.csv", rows)


def diagnostics(campaign, fingerprint, count):
    original = OUTPUT / "duration_noise_probe" / "summary.json"
    reports = {42: read_json(original)}
    for seed in NEW_SEEDS:
        dest = campaign / f"diagnostics_seed_{seed}"
        if not (dest / "summary.json").exists():
            print(f"Repeating input length and white noise checks for seed {seed}.", flush=True)
            run_probe(campaign / f"seed_{seed}", dest)
        reports[seed] = read_json(dest / "summary.json")
    if any(p["manifest_sha256"] != fingerprint or p["recordings"] != count for p in reports.values()):
        raise ValueError("A sensitivity probe uses different test data")
    combined = {
        "原始 4 秒": {model: spread([r["clean"][model]["macro_f1"] for r in reports.values()])
                    for model in ("cnn", "cnn_mamba")},
    }
    for kind, names in (
        ("duration", (("1", "1 秒，各位置平均"), ("2", "2 秒，各位置平均"))),
        ("white_noise", (("30", "4 秒＋白噪声 30 dB"), ("20", "4 秒＋白噪声 20 dB"), ("10", "4 秒＋白噪声 10 dB"))),
    ):
        for key, label in names:
            combined[label] = {model: spread([r[kind][key]["average"][model]["macro_f1"]["mean"]
                                             for r in reports.values()]) for model in ("cnn", "cnn_mamba")}
    return combined


def write_report(campaign, results, summary):
    primary, fixed = (summary["aggregate"][mode] for mode in MODES)
    main_order = sorted(MODEL_NAMES, key=lambda k: primary[k]["macro"]["f1"]["mean"], reverse=True)
    lines = [
        "# 电机声学二分类多种子验证", "",
        "沿用 seed 42 固定划分，共 902 条训练、193 条验证、194 条测试录音，测试集含 104 条 OK 和 90 条 NG。",
        "复用原 seed 42 权重与逐条预测，新增训练种子 43、44，每种模型共三次。",
        "固定模型架构、训练预算和选权重规则。主结果沿用各次验证集 OK 误报率不超过 5% 时优先最大化 NG 召回的规则。",
        "分数以三次训练的均值 ± 样本标准差报告。分类别 Recall 表示本类判对率。",
        "",
        "## 总体结果", "",
        table(["模型", "Accuracy", "Macro Precision", "Macro Recall", "Macro F1", "ROC-AUC", "NG 漏检（条）", "OK 过杀（条）"], [
            [MODEL_NAMES[name], fmt(primary[name]["accuracy"]), fmt(primary[name]["macro"]["precision"]),
             fmt(primary[name]["macro"]["recall"]), fmt(primary[name]["macro"]["f1"]),
             fmt(primary[name]["roc_auc"], percentage=False, digits=4),
             fmt(primary[name]["misses"], percentage=False), fmt(primary[name]["overkills"], percentage=False)]
            for name in main_order
        ]),
        "",
        "## 分类别结果", "",
        table(["模型", "类别", "Recall", "Precision", "F1"], [
            [MODEL_NAMES[name], label, *(fmt(primary[name]["per_class"][label][key]) for key in ("recall", "precision", "f1"))]
            for name in main_order for label in ("OK", "NG")
        ]),
        "",
        "## 各训练种子的测试结果", "",
        table(["模型", "种子", "Accuracy", "Macro F1", "NG 漏检", "OK 过杀"], [
            [MODEL_NAMES[name], seed, f"{results[seed][name][MODES[0]]['accuracy']:.2%}",
             f"{results[seed][name][MODES[0]]['macro_average']['f1']:.2%}",
             results[seed][name][MODES[0]]["confusion"]["fn"], results[seed][name][MODES[0]]["confusion"]["fp"]]
            for name in main_order for seed in SEEDS
        ]),
        "",
        "## CNN＋Mamba 的同种子对比", "",
        "下表是 CNN＋Mamba 减去对照模型的 Macro F1 差值，单位为百分点。",
        "",
        table(["对照模型", "种子 42", "种子 43", "种子 44", "均值 ± 标准差", "CNN＋Mamba 胜出"], [
            [MODEL_NAMES[key], *(f"{r['by_seed'][seed] * 100:+.2f}" for seed in SEEDS),
             f"{r['spread']['mean'] * 100:+.2f} ± {r['spread']['sample_std'] * 100:.2f}",
             f"{r['wins']}/{len(SEEDS)}"]
            for key, r in summary["paired_macro_f1"][MODES[0]].items()
        ]),
        "",
        "## 统一 0.5 阈值", "",
        table(["模型", "Accuracy", "Macro F1", "NG 漏检（条）", "OK 过杀（条）"], [
            [MODEL_NAMES[name], fmt(fixed[name]["accuracy"]), fmt(fixed[name]["macro"]["f1"]),
             fmt(fixed[name]["misses"], percentage=False), fmt(fixed[name]["overkills"], percentage=False)]
            for name in main_order
        ]),
        "",
        "## 时长和白噪声诊断", "",
        "使用三次训练的 CNN 和 CNN＋Mamba 权重分别复做输入诊断。各时长对录音内不重叠的位置取平均。",
        "每档白噪声沿用三个噪声种子，先在同一训练权重内平均，再计算不同训练种子间的均值与标准差。",
        "",
        table(["条件", "CNN Macro F1", "CNN＋Mamba Macro F1"], [
            [condition, fmt(values["cnn"]), fmt(values["cnn_mamba"])]
            for condition, values in summary["diagnostic_macro_f1"].items()
        ]),
        "",
        "## 结果范围", "",
        "每个种子的测试预测均与固定清单逐条核对，ROC-AUC、分类阈值和混淆矩阵均已复算。",
        "结果反映在同一划分上的训练随机性。现场性能和跨数据批次的表现仍需独立样本验证。",
        "",
    ]
    (campaign / "电机声学二分类多种子验证报告.md").write_text("\n".join(lines), encoding="utf-8")
    for name in main_order:
        r = primary[name]
        print(f"{MODEL_NAMES[name]} Accuracy={fmt(r['accuracy'])} Macro F1={fmt(r['macro']['f1'])} "
              f"NG misses={fmt(r['misses'], percentage=False)}", flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--results", type=Path, default=CAMPAIGN)
    args = cli.parse_args()
    manifest, fingerprint = exp.read_split(exp.ROOT / "data" / "电机数据集划分_seed42.json")
    partitions = manifest["splits"]
    results = collect(args.results, partitions, fingerprint)
    summary = {
        "manifest_sha256": fingerprint,
        "fixed_split_seed": 42, "training_seeds": list(SEEDS), "test_count": len(partitions["test"]),
        "by_seed": results,
        "aggregate": {mode: aggregate(results, mode) for mode in MODES},
        "paired_macro_f1": {mode: deltas(results, mode) for mode in MODES},
        "diagnostic_macro_f1": diagnostics(args.results, fingerprint, len(partitions["test"])),
    }
    exp.write_json(args.results / "comparison.json", summary)
    write_csv(args.results, results)
    write_report(args.results, results, summary)


if __name__ == "__main__":
    main()

