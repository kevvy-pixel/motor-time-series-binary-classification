import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch

import run_experiment as exp
from run_baselines import MonoResNet18, build_cnn_gru, train_svm, verify_predictions
from run_frontend_ablation import (
    LogMelSequenceClassifier, RawSequenceClassifier, WAVEFORM_KEYS, prepare_waveforms,
)


OUTPUT = exp.ROOT / "results"
CAMPAIGN = OUTPUT / "multi_seed_validation"
NEW_SEEDS = (43, 44)
MODEL_NAMES = {
    "svm_rbf": "RBF-SVM",
    "cnn": "CNN",
    "resnet18": "ResNet-18",
    "cnn_gru": "CNN＋GRU",
    "cnn_mamba": "CNN＋Mamba",
    "logmel_mamba": "Log-Mel＋Mamba",
    "raw_mamba": "Raw Audio＋Mamba",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def reference_directory(name):
    if name in ("cnn", "cnn_mamba"):
        base = OUTPUT
    elif name in ("logmel_mamba", "raw_mamba"):
        base = OUTPUT / "frontend_ablation"
    else:
        base = OUTPUT / "baseline_comparison"
    return base / name


def config_for_seed(seed, device, fingerprint):
    initial = read_json(OUTPUT / "config.json")
    baseline = read_json(OUTPUT / "baseline_comparison" / "config.json")
    ablation = read_json(OUTPUT / "frontend_ablation" / "config.json")
    if {r["manifest_sha256"] for r in (initial, baseline, ablation)} != {fingerprint}:
        raise ValueError("Prior results use different data splits")
    if any(r["training_seed"] != 42 for r in (initial, baseline, ablation)):
        raise ValueError("The original reports do not use training seed 42")
    checks = ("batch_size", "early_stopping_patience", "learning_rate", "optimizer", "weight_decay",
              "validation_ok_fpr_cap")
    if any(r[key] != initial[key] for r in (baseline, ablation) for key in checks):
        raise ValueError("The original optimizer or evaluation protocols differ by model")
    if baseline["epochs"] != initial["max_epochs"] or ablation["max_epochs"] != initial["max_epochs"]:
        raise ValueError("The original epoch budgets differ")
    return {
        **initial,
        "training_seed": seed,
        "device": str(device),
        "torch_version": str(torch.__version__),
        "dataset_split_seed": 42,
        "logmel_linear": ablation["logmel_linear"],
        "raw_linear": ablation["raw_linear"],
        "gru": {"layers": 2, "hidden": 192, "dropout": 0.1},
        "svm_search": {"C": [0.3, 1.0, 3.0, 10.0], "gamma_factors": [0.25, 1.0, 4.0]},
    }


def new_run(seed, device, fingerprint, result_dir):
    config = config_for_seed(seed, device, fingerprint)
    result_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = result_dir / "config.json"
    if cfg_path.exists() and read_json(cfg_path) != config:
        raise ValueError(f"Existing training settings differ for seed {seed}")
    exp.write_json(cfg_path, config)
    args = SimpleNamespace(
        seed=seed, batch=config["batch_size"], epochs=config["max_epochs"],
        patience=config["early_stopping_patience"], lr=config["learning_rate"], results=result_dir,
    )
    return args, config


def neural(factory, name, inputs, targets, normalizer, args, config, partitions, fingerprint, **options):
    print(f"Seed {args.seed} · {MODEL_NAMES[name]}", flush=True)
    result = exp.train_model(name, inputs, targets, partitions, normalizer, args, config, fingerprint,
                             model_factory=factory, **options)
    verify_predictions(args.results / name, result, partitions)
    print(f"Verified seed {args.seed} · {MODEL_NAMES[name]}", flush=True)


def make_cnn():
    return exp.MotorClassifier(use_mamba=False)


def make_cnn_mamba():
    return exp.MotorClassifier(use_mamba=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--source", type=Path, default=exp.DEFAULT_AUDIO)
    cli.add_argument("--results", type=Path, default=CAMPAIGN)
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    user = cli.parse_args()
    device = torch.device(user.device)
    user.results.mkdir(parents=True, exist_ok=True)
    manifest, fingerprint = exp.read_split(exp.ROOT / "data" / "电机数据集划分_seed42.json")
    partitions = manifest["splits"]
    samples = [row for split in exp.SPLITS for row in partitions[split]]
    sizes = [len(partitions[split]) for split in exp.SPLITS]
    for name in MODEL_NAMES:
        reference = reference_directory(name)
        verify_predictions(reference, read_json(reference / "metrics.json"), partitions)
    print("Seed 42 predictions verified for all seven original models.", flush=True)

    runs = [new_run(seed, device, fingerprint, user.results / f"seed_{seed}") for seed in NEW_SEEDS]
    exp.configure(42, device)
    array = exp.prepare_features(samples, user.source, fingerprint, exp.ROOT / "data", device, False)
    mel, labels, mean, std = exp.prepare_tensors(array, samples, sizes, device)

    for args, cfg in runs:
        svm_path = args.results / "svm_rbf" / "metrics.json"
        if svm_path.exists():
            svm = read_json(svm_path)
            if svm["manifest_sha256"] != fingerprint:
                raise ValueError(f"Existing SVM uses a different split for seed {args.seed}")
        else:
            print(f"Seed {args.seed} · RBF-SVM", flush=True)
            svm = train_svm(array, partitions, args, fingerprint)
        verify_predictions(svm_path.parent, svm, partitions)

        for name, factory in (
            ("cnn", make_cnn),
            ("cnn_gru", build_cnn_gru),
            ("cnn_mamba", make_cnn_mamba),
            ("logmel_mamba", LogMelSequenceClassifier),
            ("resnet18", MonoResNet18),
        ):
            neural(factory, name, mel, labels, (mean, std), args, cfg, partitions, fingerprint)
    del mel, labels, array
    if device.type == "cuda":
        torch.cuda.empty_cache()

    raw, labels, scaler, sample = prepare_waveforms(user.source, samples, sizes, device)
    del sample
    for args, cfg in runs:
        neural(RawSequenceClassifier, "raw_mamba", raw, labels, scaler, args, cfg,
               partitions, fingerprint, normalizer_keys=WAVEFORM_KEYS)
    print("Verified trained models for seeds 42, 43, and 44.", flush=True)


if __name__ == "__main__":
    main()

