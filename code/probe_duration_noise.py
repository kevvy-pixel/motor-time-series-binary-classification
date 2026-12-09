import csv
import json
from pathlib import Path

import numpy as np
import torch
import torchaudio

import run_experiment as exp
from verify_and_report import class_metrics


RESULTS = exp.ROOT / "results"
NAMES = {"cnn": "CNN", "cnn_mamba": "CNN＋Mamba"}
BATCH = 32
SECONDS = (1, 2)
SNRS = (30, 20, 10)
NOISE_SEEDS = (42, 43, 44)


def load_models(fingerprint, device, model_results=RESULTS):
    models, thresholds, scalers = {}, {}, {}
    for name in NAMES:
        checkpoint = torch.load(model_results / name / "best.pt", weights_only=True, map_location="cpu")
        if checkpoint["manifest_sha256"] != fingerprint:
            raise ValueError(f"{name} checkpoint differs from frozen split")
        model = exp.MotorClassifier(use_mamba=name == "cnn_mamba").to(device)
        model.load_state_dict(checkpoint["model"])
        models[name] = model.eval()
        scalers[name] = (
            checkpoint["mel_mean"].to(device)[None, None, :, None],
            checkpoint["mel_std"].to(device)[None, None, :, None],
        )
        published = json.loads((model_results / name / "metrics.json").read_text(encoding="utf-8"))
        thresholds[name] = published["validation"]["operating_threshold_logit"]
    return models, thresholds, scalers


@torch.inference_mode()
def score_audio(audio, device, models, transform, scalers, snr=None, seed=None):
    scores = {name: [] for name in models}
    generator = None if seed is None else torch.Generator(device=device).manual_seed(seed)
    for chunk in audio.split(BATCH):
        signal = chunk.to(device)
        if generator is not None:
            noise = torch.randn(signal.shape, generator=generator, device=device)
            signal = torchaudio.functional.add_noise(signal, noise, signal.new_full((len(signal),), snr))
        mel = transform(signal).clamp_min_(exp.LOG_FLOOR).log10_().unsqueeze(1)
        for name, model in models.items():
            mean, std = scalers[name]
            scores[name].append(model((mel - mean) / std).cpu().numpy().astype(np.float64))
    return {name: np.concatenate(values) for name, values in scores.items()}


def metrics(result, labels, cutoffs):
    compiled = {}
    for name, score in result.items():
        values = exp.binary_metrics(score, labels, cutoffs[name])
        errors = values["confusion"]
        ok = class_metrics(errors["tn"], errors["fn"], errors["fp"])
        ng = class_metrics(errors["tp"], errors["fp"], errors["fn"])
        compiled[name] = {
            **values,
            "macro_f1": (ok["f1"] + ng["f1"]) / 2,
            "roc_auc": exp.roc_auc(score, labels),
        }
    return compiled


def verify_original(scores, records, cutoffs, model_results=RESULTS):
    for name, variant_scores in scores.items():
        with (model_results / name / "predictions.csv").open(encoding="utf-8-sig", newline="") as handle:
            original = [row for row in csv.DictReader(handle) if row["split"] == "test"]
        if [row["file"] for row in original] != [record["path"] for record in records]:
            raise ValueError(f"{name} predictions differ from test manifest")
        expected = np.array([int(row["prediction_at_val_threshold"]) for row in original])
        if not np.array_equal(variant_scores >= cutoffs[name], expected):
            raise ValueError(f"{name} clean rerun differs from the published classification decisions")


def average_run(rows):
    return {
        name: {
            key: {
                "mean": float(np.mean([entry["metrics"][name][key] for entry in rows])),
                "min": min(entry["metrics"][name][key] for entry in rows),
                "max": max(entry["metrics"][name][key] for entry in rows),
            }
            for key in ("accuracy", "macro_f1", "ng_recall", "ok_false_positive_rate", "roc_auc")
        }
        for name in NAMES
    }


def save_report(destination, payload):
    lines = [
        "片段时长与人工加噪检查",
        "",
        "固定测试集 194 条（104 OK，90 NG）。复用同一组 4 秒训练权重及验证集阈值，重新推断。",
        "原始 4 秒录音的判定已逐条核对，与此前保存的测试预测相同。",
        "短片段分组覆盖同一录音的各个不重叠位置。1 秒取 4 个位置，2 秒取 2 个位置，分别独立判定后取平均。",
        "每个白噪声等级重复 3 次，共用同一批录音，每个等级使用相同的三个固定噪声种子。",
        "加噪 dB 是额外白噪声相对原始完整波形的等效信噪比。实际录音中的背景噪声强度仍未知。",
        "",
        "条件 | CNN Macro F1 | CNN＋Mamba Macro F1 | CNN＋Mamba NG 召回 | CNN＋Mamba OK 误报率",
    ]

    def line(title, cnn, mamba):
        return f"{title} | {cnn['macro_f1']:.2%} | {mamba['macro_f1']:.2%} | {mamba['ng_recall']:.2%} | {mamba['ok_false_positive_rate']:.2%}"

    def mean_row(block, name):
        return {key: value["mean"] for key, value in block["average"][name].items()}

    lines.append(line("原始 4 秒", payload["clean"]["cnn"], payload["clean"]["cnn_mamba"]))
    for seconds, entry in payload["duration"].items():
        lines.append(line(f"{seconds} 秒，各位置平均", mean_row(entry, "cnn"), mean_row(entry, "cnn_mamba")))
    for snr, entry in payload["white_noise"].items():
        lines.append(line(f"4 秒＋白噪声 {snr} dB，三次平均", mean_row(entry, "cnn"), mean_row(entry, "cnn_mamba")))
    lines += [
        "",
        "短片段结果用于检查现有模型对录音时长的敏感性。最合适的训练输入时长需要分别训练后比较。",
        "宽频白噪声的结果用于检查已有模型对这类扰动的敏感性。现场背景噪声需要实录并单独评估。",
    ]
    exp.write_json(destination / "summary.json", payload)
    (destination / "噪声与输入时长检查.txt").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    print("\n".join(lines), flush=True)


def run_probe(model_results=RESULTS, destination=None):
    manifest, fingerprint = exp.read_split(exp.ROOT / "data" / "电机数据集划分_seed42.json")
    records = manifest["splits"]["test"]
    labels = np.array([rec["label"] for rec in records])
    audio = torch.from_numpy(np.stack([exp.read_audio(exp.DEFAULT_AUDIO, rec) for rec in records]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp.configure(42, device)
    models, thresholds, scalers = load_models(fingerprint, device, model_results)
    transform = torchaudio.transforms.MelSpectrogram(**exp.FEATURE_CONFIG).to(device)

    def run(waveform, **noise_settings):
        return score_audio(waveform, device, models, transform, scalers, **noise_settings)

    clean = run(audio)
    verify_original(clean, records, thresholds, model_results)
    payload = {"manifest_sha256": fingerprint, "recordings": len(records), "thresholds": thresholds,
               "clean": metrics(clean, labels, thresholds), "duration": {}, "white_noise": {}}
    for seconds in SECONDS:
        parts = audio.split(seconds * exp.FEATURE_CONFIG["sample_rate"], dim=1)
        trials = [{"start_second": index * seconds, "metrics": metrics(run(part), labels, thresholds)}
                  for index, part in enumerate(parts)]
        payload["duration"][seconds] = {"trials": trials, "average": average_run(trials)}
    for snr in SNRS:
        trials = [{"seed": seed, "metrics": metrics(run(audio, snr=snr, seed=seed), labels, thresholds)}
                  for seed in NOISE_SEEDS]
        payload["white_noise"][snr] = {"trials": trials, "average": average_run(trials)}
    if destination is None:
        destination = RESULTS / "duration_noise_probe"
    destination.mkdir(parents=True, exist_ok=True)
    save_report(destination, payload)


if __name__ == "__main__":
    run_probe()

