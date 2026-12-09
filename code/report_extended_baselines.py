import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

import run_experiment as exp
from report_multi_seed_validation import MODES, SCORES, collect, fmt, spread, table, write_csv
from run_baselines import verify_predictions
from run_extended_baselines import CAMPAIGN, MODEL_NAMES, SEEDS
from run_multi_seed_validation import CAMPAIGN as prior_campaign
from run_multi_seed_validation import MODEL_NAMES as prior_models
from run_multi_seed_validation import read_json, reference_directory
from verify_and_report import classification_metrics


NAMES = {**prior_models, **MODEL_NAMES}
PRIMARY, FIXED = MODES
HEADING = "## 11. 补充基线实验"
APPENDIX = "## 附录　统一 0.5 阈值"


def load_results(partitions, fingerprint):
    results = collect(prior_campaign, partitions, fingerprint)
    counts = {name: set() for name in NAMES}
    for seed in SEEDS:
        for name in prior_models:
            directory = reference_directory(name) if seed == 42 else prior_campaign / f"seed_{seed}" / name
            counts[name].add(read_json(directory / "metrics.json").get("parameters"))
        new_seed_dir = CAMPAIGN / f"seed_{seed}"
        config = read_json(new_seed_dir / "config.json")
        if config["manifest_sha256"] != fingerprint or config["training_seed"] != seed:
            raise ValueError(f"Wrong split or seed in {new_seed_dir}")
        expected_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        for name in MODEL_NAMES:
            directory = new_seed_dir / name
            entry = read_json(directory / "metrics.json")
            if entry["variant"] != name or entry["config_sha256"] != expected_hash or not (directory / "best.pt").is_file():
                raise ValueError(f"Wrong model, configuration or missing weights in {directory}")
            verify_predictions(directory, entry, partitions)
            with (directory / "predictions.csv").open(encoding="utf-8-sig", newline="") as handle:
                validation = [row for row in csv.DictReader(handle) if row["split"] == "validation"]
            scores = np.array([float(row["ng_logit"]) for row in validation])
            labels = np.array([int(row["label"]) for row in validation])
            cutoff = entry["validation"]["operating_threshold_logit"]
            if cutoff != exp.operating_threshold(scores, labels):
                raise ValueError(f"Incorrect selected threshold in {directory}")
            counts[name].add(entry["parameters"])
            results[seed][name] = {
                "test_roc_auc": entry["test"]["roc_auc"],
                "threshold_probability": entry["validation"]["operating_threshold_probability"],
                "validation_ok_fpr": entry["validation"][PRIMARY]["ok_false_positive_rate"],
                "best_epoch": entry["best_epoch"],
                "training_seconds": entry["training_seconds"],
                **{mode: classification_metrics(entry, mode) for mode in MODES},
            }
    if any(len(values) != 1 for values in counts.values()):
        raise ValueError("Parameter count changed across seeds")
    return results, {name: values.pop() for name, values in counts.items()}


def summarize(results, mode):
    summary = {}
    for name in NAMES:
        runs = [results[seed][name] for seed in SEEDS]
        scores = [run[mode] for run in runs]
        summary[name] = {
            "accuracy": spread([row["accuracy"] for row in scores]),
            "roc_auc": spread([run["test_roc_auc"] for run in runs]),
            "ng_missed": spread([row["confusion"]["fn"] for row in scores]),
            "ok_overkill": spread([row["confusion"]["fp"] for row in scores]),
            "macro": {key: spread([row["macro_average"][key] for row in scores]) for key in SCORES},
            "per_class": {
                label: {key: spread([row["per_class"][label][key] for row in scores]) for key in SCORES}
                for label in ("OK", "NG")
            },
        }
    return summary


def paired(results, left, right):
    f1_deltas = {}
    for seed in SEEDS:
        models = results[seed]
        f1_deltas[seed] = (models[left][PRIMARY]["macro_average"]["f1"]
                           - models[right][PRIMARY]["macro_average"]["f1"])
    return {"by_seed": f1_deltas, **spread(list(f1_deltas.values()))}


def section(results, counts, summary):
    primary = summary["aggregate"][PRIMARY]
    fixed = summary["aggregate"][FIXED]
    order = sorted(NAMES, key=lambda name: primary[name]["macro"]["f1"]["mean"], reverse=True)
    comparisons = summary["paired_macro_f1"]
    pair_rows = [
        [NAMES[left], NAMES[right], *(f"{deltas['by_seed'][seed] * 100:+.2f}" for seed in SEEDS),
         f"{deltas['mean'] * 100:+.2f} ± {deltas['sample_std'] * 100:.2f}"]
        for (left, right), deltas in comparisons.items()
    ]
    best_f1 = order[0]
    lowest_fn = min(order, key=lambda name: primary[name]["ng_missed"]["mean"])
    fn = primary[lowest_fn]["ng_missed"]["mean"]
    fp = primary[lowest_fn]["ok_overkill"]["mean"]
    wave_delta = comparisons[("wave_cnn_mamba", "wave_cnn")]["mean"] * 100
    frontend_delta = comparisons[("cnn_mamba", "wave_cnn_mamba")]["mean"] * 100
    rank_auc = max(order, key=lambda name: primary[name]["roc_auc"]["mean"])
    threshold_note = (
        f"{NAMES[rank_auc]} 的平均 ROC-AUC 最高（{fmt(primary[rank_auc]['roc_auc'], percentage=False, digits=4)}）。"
        f"验证集选阈值后，该模型的测试平均漏检为 {primary[rank_auc]['ng_missed']['mean']:.2f} 条。"
        if rank_auc != best_f1 else ""
    )
    return "\n".join([
        HEADING, "",
        "### 11.1 实验设置", "",
        "新增五种基线，沿用第 2 节固定划分，每次训练输入完整 4 秒录音。训练种子为 42、43、44。"
        "两种 1D 模型输入 48 kHz 波形，共 192,000 点，使用训练集全局均值和标准差标准化。"
        "另外三种模型使用第 3 节的单通道 Log-Mel 特征。所有新增模型均从随机权重训练，沿用第 5 节的优化器、训练预算、验证集早停和阈值选择规则。", "",
        table(["模型", "输入与结构"], [
            ["1D-CNN", "波形依次经过三层无填充 Conv1d，输出通道为 16、32、64，核长及步长分别为 (128,64)、(5,3)、(5,2)。每层使用 BatchNorm 和 GELU。平均池化核长 8、步长 5，加上线性投影后得到 99 × 192 序列，接共享分类头。"],
            ["1D-CNN＋Mamba", "沿用相同 1D 卷积和分类头，在 99 × 192 序列上加入两层与主模型同配置的残差 Mamba。两种 1D 模型的卷积与分类头在同一种子下具有相同初始权重。卷积与池化决定局部输入覆盖 80 ms，输出时间步间隔为 40 ms。"],
            ["CNN＋BiGRU", "复用主模型 2D CNN、线性投影和分类头，时序模块为两层双向 GRU，每方向隐藏宽度 96，拼接后宽度 192。"],
            ["CNN＋Transformer", "复用主模型 2D CNN、线性投影和分类头，时序模块为两层 Pre-LN Transformer Encoder，4 个全局自注意力头，前馈层宽度 256，加入可学习的位置编码。"],
            ["MobileNetV2", "使用 TorchVision 的标准 1.0 倍宽度架构，将首层改为单通道输入，采用全局池化和单 logit 分类头。"],
        ]), "",
        "时序模型使用相同的 LayerNorm、时间均值池化和二分类头。每次训练先以验证集 BCE 选择权重，再在验证集 OK 误判为 NG 的比例不超过 5% 的条件下最大化 NG 召回率，并将该阈值应用到测试集。", "",
        "### 11.2 总体对比", "",
        "两类共 194 条测试录音（104 OK、90 NG）。各项指标为三个训练种子的均值 ± 样本标准差。ROC-AUC 由连续预测分数计算。", "",
        table(["模型", "参数量", "Accuracy", "Macro Precision", "Macro Recall", "Macro F1", "ROC-AUC", "NG 漏检", "OK 过杀"], [
            [NAMES[name], f"{counts[name]:,}" if counts[name] is not None else "—", fmt(primary[name]["accuracy"]),
             *(fmt(primary[name]["macro"][key]) for key in SCORES),
             fmt(primary[name]["roc_auc"], percentage=False, digits=4),
             fmt(primary[name]["ng_missed"], percentage=False), fmt(primary[name]["ok_overkill"], percentage=False)]
            for name in order
        ]), "",
        f"{NAMES[best_f1]} 的平均 Macro F1 最高，为 {fmt(primary[best_f1]['macro']['f1'])}。"
        f"{NAMES[lowest_fn]} 的平均 NG 漏检最少，每次测试漏检 {fn:.2f} 条，平均过杀 {fp:.2f} 条。"
        + threshold_note, "",
        "### 11.3 分类别指标", "",
        "每一类的 Recall 等于该类判对的样本比例（分类别 Acc）。", "",
        table(["模型", "类别", "Recall（本类 Acc）", "Precision", "F1"], [
            [NAMES[name], label, *(fmt(primary[name]["per_class"][label][key]) for key in ("recall", "precision", "f1"))]
            for name in order for label in ("OK", "NG")
        ]), "",
        "### 11.4 按种子对比", "",
        "新增模型的逐次结果如下。阈值为验证集选出的 NG 概率阈值。", "",
        table(["模型", "种子", "阈值", "Accuracy", "Macro F1", "ROC-AUC", "NG 漏检", "OK 过杀"], [
            [NAMES[name], seed, f"{run['threshold_probability']:.6f}", f"{e['accuracy']:.2%}",
             f"{e['macro_average']['f1']:.2%}", f"{run['test_roc_auc']:.4f}", e["confusion"]["fn"], e["confusion"]["fp"]]
            for name in MODEL_NAMES for seed in SEEDS
            for run in [results[seed][name]] for e in [run[PRIMARY]]
        ]), "",
        "下表给出同一种子下前一模型减去后一模型的 Macro F1，单位为百分点。", "",
        table(["比较模型", "对照模型", "种子 42", "种子 43", "种子 44", "均值 ± 标准差"], pair_rows), "",
        f"在波形卷积前端下，加入 Mamba 后的平均 Macro F1 变化为 {wave_delta:+.2f} 个百分点。"
        f"两种 Mamba 模型使用同样长度和宽度的输入序列，时频 CNN 前端相对 1D 波形卷积前端的平均 Macro F1 差为 {frontend_delta:+.2f} 个百分点。"
        f"共享时频 CNN 前端时，CNN＋BiGRU 平均漏检 {primary['cnn_bigru']['ng_missed']['mean']:.2f} 条，"
        f"CNN＋GRU 平均漏检 {primary['cnn_gru']['ng_missed']['mean']:.2f} 条。"
        "差值对应本实验的具体结构与训练配置。三个种子共用同一批测试录音，标准差反映训练波动。", "",
        "### 11.5 统一 0.5 阈值", "",
        table(["模型", "Accuracy", "Macro F1", "NG 漏检", "OK 过杀"], [
            [NAMES[name], fmt(fixed[name]["accuracy"]), fmt(fixed[name]["macro"]["f1"]),
             fmt(fixed[name]["ng_missed"], percentage=False), fmt(fixed[name]["ok_overkill"], percentage=False)]
            for name in order
        ]), "",
        "复现脚本位于 `code/run_extended_baselines.py` 和 `code/report_extended_baselines.py`。"
        "原始录音目录移动时，可通过训练脚本的 `--source` 参数指定新位置。"
        "新增模型的权重、训练曲线、预测和配置位于 `results/extended_baselines/seed_42/`、`seed_43/`、`seed_44/`。"
        "十二种模型的逐次分类别指标及总体汇总位于 `results/extended_baselines/classification_all_seeds.csv` 和 `comparison.json`，包含两套阈值规则。", "",
    ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", required=True, type=Path, help="Existing Markdown report to update")
    args = parser.parse_args()
    manifest, fingerprint = exp.read_split(exp.ROOT / "data" / "电机数据集划分_seed42.json")
    partitions = manifest["splits"]
    results, counts = load_results(partitions, fingerprint)
    pairs = {
        (left, right): paired(results, left, right)
        for left, right in (
            ("cnn_mamba", "cnn_transformer"), ("cnn_mamba", "cnn_bigru"), ("cnn_bigru", "cnn_gru"),
            ("wave_cnn_mamba", "wave_cnn"), ("wave_cnn_mamba", "raw_mamba"),
            ("cnn_mamba", "wave_cnn_mamba"), ("mobilenetv2", "resnet18"),
        )
    }
    summary = {
        "manifest_sha256": fingerprint,
        "fixed_split_seed": 42,
        "training_seeds": SEEDS,
        "test_count": len(partitions["test"]),
        "parameters": counts,
        "by_seed": results,
        "aggregate": {mode: summarize(results, mode) for mode in MODES},
        "paired_macro_f1": pairs,
    }
    report = args.report.read_text(encoding="utf-8-sig")
    if report.count(APPENDIX) != 1 or report.count(HEADING) > 1:
        raise ValueError("Expected one appendix marker and at most one extended baseline section")
    before, after = report.split(APPENDIX, 1)
    before = before.split(HEADING, 1)[0].rstrip()
    report = before + "\n\n" + section(results, counts, summary) + "\n" + APPENDIX + after
    summary["paired_macro_f1"] = {f"{left}_vs_{right}": delta for (left, right), delta in pairs.items()}
    exp.write_json(CAMPAIGN / "comparison.json", summary)
    write_csv(CAMPAIGN, results)
    temp_report = args.report.with_suffix(".tmp")
    temp_report.write_text(report, encoding="utf-8")
    temp_report.replace(args.report)
    print(f"Verified {len(NAMES)} models across {len(SEEDS)} seeds and updated {args.report}.")


if __name__ == "__main__":
    main()
