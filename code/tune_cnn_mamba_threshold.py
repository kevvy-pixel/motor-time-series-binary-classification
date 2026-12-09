import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


POLICIES = {
    "validation_fn_max_3": ("验证集最多漏 3 条", 3),
    "validation_fn_max_2": ("验证集最多漏 2 条", 2),
    "validation_fn_zero": ("验证集零漏检", 0),
}
REFERENCE = "original"
TRIAL = "validation_fn_max_2"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def fingerprint(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def sigmoid(logit):
    return 1 / (1 + math.exp(-logit))


def evaluate(rows, cutoff):
    tn = fp = fn = tp = 0
    for record in rows:
        actual = int(record["label"])
        flagged = float(record["ng_logit"]) >= cutoff
        if actual:
            if flagged:
                tp += 1
            else:
                fn += 1
        elif flagged:
            fp += 1
        else:
            tn += 1
    return {
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "ng_count": tp + fn, "ok_count": tn + fp,
        "miss_rate": fn / (tp + fn), "overkill_rate": fp / (tn + fp),
        "ng_recall": tp / (tp + fn), "accuracy": (tp + tn) / len(rows),
    }


def rate(row, which):
    conf = row["confusion"]
    numerator, denominator = (conf["fn"], row["ng_count"]) if which == "fn" else (conf["fp"], row["ok_count"])
    return f"{numerator}/{denominator}（{numerator/denominator:.2%}）"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    root = args.project
    model = root / "results" / "cnn_mamba"
    manifest = root / "data" / "电机数据集划分_seed42.json"
    existing = read_json(model / "metrics.json")
    archived_config = read_json(root / "results" / "config.json")
    sha = fingerprint(manifest)
    if sha != archived_config["manifest_sha256"]:
        raise ValueError("Original checkpoint run used a different split")

    prediction_path = model / "predictions.csv"
    with prediction_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    splits = {split: [r for r in rows if r["split"] == split] for split in ("validation", "test")}
    frozen = read_json(manifest)["splits"]
    for split, values in splits.items():
        if [(r["file"], r["label"]) for r in values] != [(r["path"], str(r["label"])) for r in frozen[split]]:
            raise ValueError(f"{split} predictions differ from the frozen manifest")
        if not all(math.isfinite(float(r["ng_logit"])) for r in values):
            raise ValueError(f"{split} contains invalid scores")

    # Select all candidate cutoffs exclusively from ordered NG scores in the validation set.
    positives = sorted(float(r["ng_logit"]) for r in splits["validation"] if r["label"] == "1")
    cutoffs = {REFERENCE: existing["validation"]["operating_threshold_logit"],
               **{key: positives[allowed] for key, (_, allowed) in POLICIES.items()}}
    labels = {REFERENCE: "原阈值", **{key: label for key, (label, _) in POLICIES.items()}}
    results = {
        key: {"label": labels[key], "threshold_logit": cutoff, "threshold_probability": sigmoid(cutoff),
              **{split: evaluate(values, cutoff) for split, values in splits.items()}}
        for key, cutoff in cutoffs.items()
    }
    old = results[REFERENCE]
    if (old["validation"]["confusion"] != existing["validation"]["at_validation_threshold"]["confusion"]
            or old["test"]["confusion"] != existing["test"]["at_validation_threshold"]["confusion"]):
        raise ValueError("Original confusion matrix could not be reproduced")
    for key, (_, allowed) in POLICIES.items():
        if results[key]["validation"]["confusion"]["fn"] > allowed:
            raise ValueError(f"Cutoff {key} violates its validation budget")
        increased = math.nextafter(cutoffs[key], math.inf)
        if evaluate(splits["validation"], increased)["confusion"]["fn"] <= allowed:
            raise ValueError(f"Cutoff {key} is not maximal under its validation budget")

    record = {
        "model": "cnn_mamba", "checkpoint": "results/cnn_mamba/best.pt",
        "checkpoint_sha256": fingerprint(model / "best.pt"),
        "manifest_sha256": sha, "prediction_sha256": fingerprint(prediction_path),
        "decision_rule": "NG if logit >= threshold_logit",
        "trial_policy": TRIAL,
        "policies": results,
    }
    dest = root / "results" / "threshold_tuning" / "cnn_mamba"
    dest.mkdir(parents=True, exist_ok=True)
    tmp = dest / "thresholds.tmp"
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(dest / "thresholds.json")
    temp = dest / "predictions.tmp"
    with temp.open("w", encoding="utf-8-sig", newline="") as handle:
        columns = ["split", "file", "label", "ng_logit", *cutoffs]
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            score = float(row["ng_logit"])
            writer.writerow({**{k: row[k] for k in ("split", "file", "label", "ng_logit")},
                             **{key: int(score >= cutoff) for key, cutoff in cutoffs.items()}})
    temp.replace(dest / "predictions_by_threshold.csv")

    lines = [
        "# CNN＋Mamba 阈值复评",
        "",
        "沿用最佳权重及固定数据划分。候选阈值按验证集的漏检预算独立计算，使用满足预算的最高阈值。"
        "测试列为同一批 194 条录音的复评结果。",
        "",
        "| 阈值设置 | NG 分数阈值 | 验证集漏杀 | 验证集过杀 | 测试集漏杀 | 测试集过杀 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for outcome in results.values():
        v, t = outcome["validation"], outcome["test"]
        lines.append(
            f"| {outcome['label']} | {outcome['threshold_probability']:.8f} | "
            f"{rate(v, 'fn')} | {rate(v, 'fp')} | {rate(t, 'fn')} | {rate(t, 'fp')} |"
        )
    lines += [
        "",
        f"偏重压低漏杀的试用点为 {results[TRIAL]['threshold_probability']:.12f}，"
        f"实际判定使用完整 logit 阈值 {cutoffs[TRIAL]:.17g}。",
        "漏杀指真实 NG 判成 OK。过杀指真实 OK 判成 NG。以上结果对应本次验证和测试样本，"
        "可用另一批独立样本确认试用点表现。",
        "",
    ]
    (dest / "CNN-Mamba阈值复评.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

