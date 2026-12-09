import argparse
import csv
import hashlib
import json
import math
import os
import random
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torchaudio
from torch import nn
from torch.nn import functional as F

from pure_torch_mamba import MambaResidualBlock


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIO = Path(os.environ.get("MOTOR_AUDIO_ROOT", ROOT / "data" / "tdms"))
EXPECTED_MANIFEST = "34d7e342a323a39eb9620e528e63c90421d4b0eef951424ce213077192ce7c1a"
UPSTREAM_COMMIT_BLOB = "689599e3f836ea6061d52eba62ceec7c04239b47"
SPLITS = ("train", "validation", "test")
INPUT_SHAPE = (1, 128, 396)
FEATURE_CONFIG = {
    "sample_rate": 48000,
    "n_fft": 2048,
    "win_length": 2048,
    "hop_length": 480,
    "f_min": 0.0,
    "f_max": 24000.0,
    "n_mels": 128,
    "power": 2.0,
    "center": False,
    "mel_scale": "htk",
    "norm": None,
}
LOG_FLOOR = 1e-12
STDEV_FLOOR = 1e-6
EVAL_FPR = 0.05


def write_json(path, payload):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def save_checkpoint(path, payload):
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def read_split(path):
    content = path.read_bytes()
    fingerprint = hashlib.sha256(content).hexdigest()
    if fingerprint != EXPECTED_MANIFEST:
        raise ValueError("The manifest does not match the frozen seed 42 split")
    manifest = json.loads(content)
    return manifest, fingerprint


def read_audio(root, record):
    path = root / record["path"]
    with path.open("rb") as handle:
        signature, flags, version, segment_size, raw_offset = struct.unpack("<4sIIQQ", handle.read(28))
        if (signature, flags, version) != (b"TDSm", 14, 4713):
            raise ValueError(f"Unexpected TDMS header: {path}")
        handle.seek(28 + raw_offset)
        waveform = handle.read()
    if len(waveform) != segment_size - raw_offset or len(waveform) != 192000 * 8:
        raise ValueError(f"Expected 192000 waveform samples: {path}")
    if hashlib.sha256(waveform).hexdigest() != record["waveform_sha256"]:
        raise ValueError(f"Waveform changed after the split was frozen: {path}")
    raw = np.frombuffer(waveform, dtype="<f8").astype(np.float32)
    if not np.isfinite(raw).all():
        raise ValueError(f"Invalid waveform values: {path}")
    return raw


def prepare_features(records, source, fingerprint, directory, device, rebuild):
    features = directory / "logmel_48k_4s.npy"
    info = directory / "logmel_48k_4s.json"
    config = {
        "manifest_sha256": fingerprint,
        "feature_config": FEATURE_CONFIG,
        "log_floor": LOG_FLOOR,
        "shape": [len(records), *INPUT_SHAPE],
        "dtype": "float32",
    }
    if not rebuild and features.exists() and info.exists():
        cached = np.load(features, mmap_mode="r", allow_pickle=False)
        if json.loads(info.read_text(encoding="utf-8")) == config and cached.shape == tuple(config["shape"]):
            print(f"Loaded cached features {tuple(cached.shape)}", flush=True)
            return cached
        del cached

    transform = torchaudio.transforms.MelSpectrogram(**FEATURE_CONFIG).to(device)
    temp = features.with_name("logmel_48k_4s.partial.npy")
    array = np.lib.format.open_memmap(temp, "w+", dtype=np.float32, shape=tuple(config["shape"]))
    batch_size = 32
    with torch.inference_mode():
        for start in range(0, len(records), batch_size):
            stop = min(start + batch_size, len(records))
            batch = np.stack([read_audio(source, rec) for rec in records[start:stop]])
            signal = torch.from_numpy(batch).to(device)
            mel = transform(signal).clamp_min(LOG_FLOOR).log10()
            if mel.shape != (stop - start, *INPUT_SHAPE[1:]):
                raise RuntimeError(f"Unexpected Log-Mel shape: {tuple(mel.shape)}")
            if not torch.isfinite(mel).all().item():
                raise RuntimeError("Log-Mel transform returned non-finite values")
            array[start:stop, 0] = mel.cpu().numpy()
            if stop == len(records) or stop % 256 == 0:
                print(f"Log-Mel: {stop}/{len(records)}", flush=True)
    array.flush()
    del array
    temp.replace(features)
    write_json(info, config)
    return np.load(features, mmap_mode="r", allow_pickle=False)


class MotorClassifier(nn.Module):
    def __init__(self, use_mamba):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        self.project = nn.Linear(64 * 8, 192)
        self.norm = nn.LayerNorm(192)
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(192, 1))
        self.temporal = nn.Sequential(*(MambaResidualBlock(192, 16, 0.1) for _ in range(2 if use_mamba else 0)))

    def encode(self, x):
        image = self.encoder(x)
        # Pool neighboring frequencies into 8 ordered bands and preserve each time step.
        bands = F.avg_pool2d(image, kernel_size=(4, 1))
        return self.project(bands.permute(0, 3, 1, 2).flatten(2))

    def forward(self, x):
        sequence = self.temporal(self.encode(x))
        pooled = self.norm(sequence).mean(dim=1)
        return self.head(pooled).squeeze(-1)


def configure(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
    else:
        torch.set_num_threads(min(8, torch.get_num_threads()))


def prepare_tensors(feature_array, records, split_sizes, device):
    features = torch.tensor(feature_array, dtype=torch.float32, device=device)
    labels = torch.tensor([row["label"] for row in records], dtype=torch.float32, device=device)
    input_train_count = split_sizes[0]
    std, mean = torch.std_mean(features[:input_train_count], dim=(0, 1, 3), correction=0)
    std = std.clamp_min(STDEV_FLOOR)
    features.sub_(mean[None, None, :, None]).div_(std[None, None, :, None])
    return features.split(split_sizes), labels.split(split_sizes), mean.cpu(), std.cpu()


def roc_auc(scores, labels):
    pos, neg = scores[labels == 1], scores[labels == 0]
    compared = pos[:, None] - neg[None, :]
    return float(np.mean((compared > 0) + 0.5 * (compared == 0)))


def binary_metrics(scores, labels, threshold):
    predicted = scores >= threshold
    actual = labels == 1
    tp = int(np.sum(predicted & actual))
    fp = int(np.sum(predicted & ~actual))
    fn = int(np.sum(~predicted & actual))
    tn = int(np.sum(~predicted & ~actual))
    return {
        "accuracy": (tp + tn) / len(labels),
        "f1_ng": 2 * tp / max(1, 2 * tp + fp + fn),
        "ng_recall": tp / (tp + fn),
        "ok_false_positive_rate": fp / (fp + tn),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def operating_threshold(scores, labels):
    candidates = [np.nextafter(np.max(scores), np.inf), *np.unique(scores)]
    eligible = []
    for cutoff in candidates:
        result = binary_metrics(scores, labels, cutoff)
        if result["ok_false_positive_rate"] <= EVAL_FPR:
            eligible.append((result["ng_recall"], -result["ok_false_positive_rate"], cutoff))
    return float(max(eligible)[2])


@torch.inference_mode()
def evaluate(model, features, labels, batch_size):
    model.eval()
    logit = torch.cat([model(part) for part in features.split(batch_size)])
    loss = F.binary_cross_entropy_with_logits(logit, labels).item()
    return logit.cpu().numpy().astype(np.float64), labels.cpu().numpy().astype(np.int64), loss


def csv_write(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def probability(logit):
    return 1.0 / (1.0 + math.exp(-max(-80, min(80, logit))))


def train_model(
    variant, sets, targets, records, normalizer, args, run_config, fingerprint, *,
    model_factory=None, normalizer_keys=("mel_mean", "mel_std"),
):
    directory = args.results / variant
    directory.mkdir(exist_ok=True, parents=True)
    best_path = directory / "best.pt"
    latest_path = directory / "latest.pt"
    completed = directory / "metrics.json"
    device = sets[0].device
    cfg_id = hashlib.sha256(json.dumps(run_config, sort_keys=True).encode()).hexdigest()
    if completed.exists():
        result = json.loads(completed.read_text(encoding="utf-8"))
        if result["config_sha256"] != cfg_id:
            raise ValueError(f"Existing results use a different configuration: {directory}")
        print(f"Reusing completed {variant}", flush=True)
        return result

    configure(args.seed, device)
    model = (MotorClassifier(variant == "cnn_mamba") if model_factory is None else model_factory()).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    print(f"{variant}: {sum(p.numel() for p in model.parameters()):,} parameters", flush=True)
    training, validation, testing = sets
    train_y, val_y, test_y = targets
    history, best_loss, best_epoch = [], float("inf"), 0
    if latest_path.exists():
        last = torch.load(latest_path, map_location=device, weights_only=True)
        if last["config_sha256"] != cfg_id:
            raise ValueError(f"Existing checkpoint uses a different configuration: {directory}")
        model.load_state_dict(last["model"])
        optimizer.load_state_dict(last["optimizer"])
        history, best_loss, best_epoch = last["history"], last["best_loss"], last["best_epoch"]
        print(f"Resuming {variant} at epoch {len(history) + 1}", flush=True)

    for epoch in range(len(history) + 1, args.epochs + 1):
        if epoch - 1 - best_epoch >= args.patience:
            break
        begin = time.perf_counter()
        model.train()
        configure(args.seed + 100000 + epoch, device)
        order_rng = torch.Generator().manual_seed(args.seed + 1000 + epoch)
        batches = torch.randperm(len(training), generator=order_rng).to(device).split(args.batch)
        training_loss = torch.zeros((), device=device)
        for batch_id, index in enumerate(batches, 1):
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(training[index]), train_y[index])
            loss.backward()
            optimizer.step()
            training_loss.add_(loss.detach() * len(index))
            if epoch == 1 and batch_id in (1, 5, 15):
                print(f"{variant} first epoch batch {batch_id}/{len(batches)} elapsed={time.perf_counter() - begin:.1f}s",
                      flush=True)
        train_loss = (training_loss / len(training)).item()
        val_scores, val_labels, val_loss = evaluate(model, validation, val_y, args.batch)
        if not math.isfinite(train_loss) or not math.isfinite(val_loss):
            raise RuntimeError(f"Nonfinite loss in {variant} at epoch {epoch}")
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_auc": roc_auc(val_scores, val_labels),
            "val_ng_recall_at_0_5": binary_metrics(val_scores, val_labels, 0.0)["ng_recall"],
            "val_ok_fpr_at_0_5": binary_metrics(val_scores, val_labels, 0.0)["ok_false_positive_rate"],
            "seconds": time.perf_counter() - begin,
        }
        history.append(row)
        if val_loss < best_loss - 1e-5:
            best_loss, best_epoch = val_loss, epoch
            save_checkpoint(best_path, {
                "variant": variant,
                "epoch": epoch,
                "manifest_sha256": fingerprint,
                "config_sha256": cfg_id,
                "model": model.state_dict(),
                **dict(zip(normalizer_keys, normalizer, strict=True)),
            })
        save_checkpoint(latest_path, {
            "config_sha256": cfg_id,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "history": history,
            "best_loss": best_loss,
            "best_epoch": best_epoch,
        })
        csv_write(directory / "history.csv", history)
        print(f"{variant} {epoch:02d}/{args.epochs} train={train_loss:.5f} val={val_loss:.5f} "
              f"AUC={row['val_auc']:.5f} time={row['seconds']:.1f}s best={best_epoch}", flush=True)

    selected = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(selected["model"])
    val_scores, val_labels, val_loss = evaluate(model, validation, val_y, args.batch)
    threshold = operating_threshold(val_scores, val_labels)
    test_scores, test_labels, test_loss = evaluate(model, testing, test_y, args.batch)
    prediction_rows = []
    for split, scores, labels in (("validation", val_scores, val_labels), ("test", test_scores, test_labels)):
        for record, score, label in zip(records[split], scores, labels, strict=True):
            prediction_rows.append({
                "split": split, "file": record["path"], "label": int(label),
                "ng_logit": float(score), "ng_probability": probability(score),
                "prediction_at_0_5": int(score >= 0.0), "prediction_at_val_threshold": int(score >= threshold),
            })
    csv_write(directory / "predictions.csv", prediction_rows)
    result = {
        "variant": variant,
        "config_sha256": cfg_id,
        "parameters": sum(p.numel() for p in model.parameters()),
        "epochs_ran": len(history),
        "best_epoch": best_epoch,
        "training_seconds": sum(row["seconds"] for row in history),
        "validation": {
            "loss": val_loss,
            "roc_auc": roc_auc(val_scores, val_labels),
            "operating_threshold_logit": threshold,
            "operating_threshold_probability": probability(threshold),
            "at_validation_threshold": binary_metrics(val_scores, val_labels, threshold),
        },
        "test": {
            "loss": test_loss,
            "roc_auc": roc_auc(test_scores, test_labels),
            "at_0_5": binary_metrics(test_scores, test_labels, 0.0),
            "at_validation_threshold": binary_metrics(test_scores, test_labels, threshold),
        },
    }
    write_json(completed, result)
    print(f"{variant} complete. Test AUC {result['test']['roc_auc']:.5f}", flush=True)
    return result


def benchmark(sets, targets, args):
    device = sets[0].device
    for variant in ("cnn", "cnn_mamba"):
        configure(args.seed, device)
        model = MotorClassifier(variant == "cnn_mamba").to(device)
        batch = sets[0][:args.batch]
        target = targets[0][:args.batch]
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        print(f"Benchmark {variant} with {len(batch)} recordings", flush=True)
        with torch.no_grad():
            print("Sequence shape:", tuple(model.encode(batch[:1]).shape), flush=True)
        for step in range(3):
            begin = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(batch), target)
            loss.backward()
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            print(f"  step {step + 1}: {time.perf_counter() - begin:.3f}s, loss {loss.item():.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_AUDIO)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "电机数据集划分_seed42.json")
    parser.add_argument("--cache", type=Path, default=ROOT / "data")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--rebuild-features", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    args.results.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    configure(args.seed, device)
    print(f"PyTorch {torch.__version__} / TorchAudio {torchaudio.__version__} / "
          f"{torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'}", flush=True)
    manifest, fingerprint = read_split(args.manifest)
    partitions = manifest["splits"]
    records = [record for split in SPLITS for record in partitions[split]]
    split_sizes = [len(partitions[split]) for split in SPLITS]
    array = prepare_features(records, args.source, fingerprint, args.cache, device, args.rebuild_features)
    sets, targets, mean, std = prepare_tensors(array, records, split_sizes, device)
    if args.benchmark:
        benchmark(sets, targets, args)
        return

    run_config = {
        "dataset": manifest["dataset"],
        "manifest_sha256": fingerprint,
        "split_counts": manifest["counts"],
        "training_seed": args.seed,
        "batch_size": args.batch,
        "max_epochs": args.epochs,
        "early_stopping_patience": args.patience,
        "checkpoint_metric": "lowest validation binary cross-entropy, minimum improvement 1e-5",
        "learning_rate": args.lr,
        "optimizer": "AdamW",
        "weight_decay": 0.01,
        "input_shape": list(INPUT_SHAPE),
        "features": FEATURE_CONFIG,
        "log_floor": LOG_FLOOR,
        "normalization": "per-Mel-band mean and population standard deviation computed on training data only",
        "model_sequence": [99, 192],
        "mamba_depth": 2,
        "mamba_state_size": 16,
        "mamba_source_git_blob": UPSTREAM_COMMIT_BLOB,
        "validation_ok_fpr_cap": EVAL_FPR,
        "device": str(device),
        "torch_version": str(torch.__version__),
        "torchaudio_version": str(torchaudio.__version__),
    }
    write_json(args.results / "config.json", run_config)
    results = [
        train_model(name, sets, targets, partitions, (mean, std), args, run_config, fingerprint)
        for name in ("cnn", "cnn_mamba")
    ]
    write_json(args.results / "summary.json", {
        "config": run_config,
        "models": results,
        "mamba_minus_cnn": {
            "test_auc": results[1]["test"]["roc_auc"] - results[0]["test"]["roc_auc"],
            "test_ng_recall_at_0_5": results[1]["test"]["at_0_5"]["ng_recall"] - results[0]["test"]["at_0_5"]["ng_recall"],
            "test_ok_fpr_at_0_5": results[1]["test"]["at_0_5"]["ok_false_positive_rate"] - results[0]["test"]["at_0_5"]["ok_false_positive_rate"],
        },
    })
    print(f"Experiment complete: {args.results / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()

