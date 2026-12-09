import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace

import torch
import torchvision
from torch import nn
from torchvision.models import mobilenet_v2

import run_experiment as exp
from run_baselines import verify_predictions
from run_frontend_ablation import RAW_LENGTH, STEPS, WAVEFORM_KEYS, WIDTH, prepare_waveforms
from run_multi_seed_validation import NEW_SEEDS, config_for_seed, read_json


CAMPAIGN = exp.ROOT / "results" / "extended_baselines"
SEEDS = (42, *NEW_SEEDS)
MODEL_NAMES = {
    "wave_cnn": "1D-CNN",
    "wave_cnn_mamba": "1D-CNN＋Mamba",
    "cnn_bigru": "CNN＋BiGRU",
    "cnn_transformer": "CNN＋Transformer",
    "mobilenetv2": "MobileNetV2",
}
WAVE_CONVS = ((1, 16, 128, 64), (16, 32, 5, 3), (32, 64, 5, 2))
WAVE_POOL = (8, 5)
TRANSFORMER_HEADS = 4
TRANSFORMER_FF = 256
BIGRU_HIDDEN = WIDTH // 2


class WaveCNN(exp.MotorClassifier):
    def __init__(self, use_mamba):
        # Initialize the shared encoder, projection and head identically in the paired runs.
        super().__init__(use_mamba=False)
        layers = []
        for in_channels, out_channels, kernel, stride in WAVE_CONVS:
            layers.extend((
                nn.Conv1d(in_channels, out_channels, kernel, stride, bias=False),
                nn.BatchNorm1d(out_channels),
                nn.GELU(),
            ))
        self.encoder = nn.Sequential(*layers, nn.AvgPool1d(*WAVE_POOL))
        self.project = nn.Linear(WAVE_CONVS[-1][1], WIDTH)
        if use_mamba:
            self.temporal = nn.Sequential(*(exp.MambaResidualBlock(WIDTH, 16, 0.1) for _ in range(2)))

    def encode(self, waveforms):
        return self.project(self.encoder(waveforms.unsqueeze(1)).transpose(1, 2))


class BiGRUSequence(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(WIDTH, BIGRU_HIDDEN, num_layers=2, batch_first=True,
                          dropout=0.1, bidirectional=True)

    def forward(self, sequence):
        output, _ = self.gru(sequence)
        return output


class TransformerSequence(nn.Module):
    def __init__(self):
        super().__init__()
        self.positions = nn.Parameter(torch.empty(1, STEPS, WIDTH))
        nn.init.normal_(self.positions, std=0.02)
        self.layers = nn.Sequential(*(
            nn.TransformerEncoderLayer(
                WIDTH, TRANSFORMER_HEADS, dim_feedforward=TRANSFORMER_FF,
                dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
            )
            for _ in range(2)
        ))

    def forward(self, sequence):
        return self.layers(sequence + self.positions[:, :sequence.shape[1]])


class MonoMobileNetV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = mobilenet_v2(weights=None, num_classes=1, width_mult=1.0, dropout=0.1)
        self.net.features[0][0] = nn.Conv2d(1, 32, 3, stride=2, padding=1, bias=False)
        nn.init.kaiming_normal_(self.net.features[0][0].weight, mode="fan_out", nonlinearity="relu")

    def forward(self, features):
        return self.net(features).squeeze(-1)


def build_sequence_model(temporal):
    model = exp.MotorClassifier(use_mamba=False)
    model.temporal = temporal()
    return model


MEL_FACTORIES = {
    "cnn_bigru": lambda: build_sequence_model(BiGRUSequence),
    "cnn_transformer": lambda: build_sequence_model(TransformerSequence),
    "mobilenetv2": MonoMobileNetV2,
}
WAVE_FACTORIES = {
    "wave_cnn": lambda: WaveCNN(False),
    "wave_cnn_mamba": lambda: WaveCNN(True),
}


def smoke_test(device):
    raw = torch.zeros(2, RAW_LENGTH, device=device)
    mel = torch.zeros(2, *exp.INPUT_SHAPE, device=device)
    for factories, inputs in ((MEL_FACTORIES, mel), (WAVE_FACTORIES, raw)):
        for name, factory in factories.items():
            exp.configure(42, device)
            model = factory().to(device)
            logits = model(inputs)
            if logits.shape != (2,) or not torch.isfinite(logits).all():
                raise ValueError(f"Invalid logits from {name}")
            if hasattr(model, "encode") and model.encode(inputs).shape != (2, STEPS, WIDTH):
                raise ValueError(f"Invalid encoded sequence from {name}")
            logits.mean().backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise ValueError(f"Invalid gradients from {name}")
            print(f"Verified forward and backward pass for {name}: {sum(p.numel() for p in model.parameters()):,} parameters")
    pairs = ((MEL_FACTORIES["cnn_bigru"], MEL_FACTORIES["cnn_transformer"]),
             tuple(WAVE_FACTORIES.values()))
    for left_factory, right_factory in pairs:
        exp.configure(42, device)
        left = left_factory().state_dict()
        exp.configure(42, device)
        right = right_factory().state_dict()
        shared = (key for key in left if not key.startswith("temporal."))
        if any(not torch.equal(left[key], right[key]) for key in shared):
            raise ValueError("Shared frontend or head initialization differs")


def make_runs(device, fingerprint, result_dir):
    source_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for seed in SEEDS:
        cfg = {**config_for_seed(seed, device, fingerprint),
               "extended_runner_sha256": source_hash,
               "torchvision_version": str(torchvision.__version__),
               "extended_models": {
                   "wave_convs_in_out_kernel_stride": [list(layer) for layer in WAVE_CONVS],
                   "wave_pool_kernel_stride": list(WAVE_POOL),
                   "wave_normalization": "global mean and population standard deviation, training waveforms only",
                   "bigru": {"layers": 2, "hidden_per_direction": BIGRU_HIDDEN, "dropout": 0.1},
                   "transformer": {"layers": 2, "heads": TRANSFORMER_HEADS, "ff_width": TRANSFORMER_FF,
                                   "norm_first": True, "dropout": 0.1, "position": "learned"},
                   "mobilenetv2": {"input_channels": 1, "width_mult": 1.0, "dropout": 0.1, "weights": None},
               }}
        seed_dir = result_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = seed_dir / "config.json"
        if cfg_path.exists() and read_json(cfg_path) != cfg:
            raise ValueError(f"Existing training settings differ for seed {seed}")
        exp.write_json(cfg_path, cfg)
        args = SimpleNamespace(seed=seed, batch=cfg["batch_size"], epochs=cfg["max_epochs"],
                               patience=cfg["early_stopping_patience"], lr=cfg["learning_rate"], results=seed_dir)
        yield args, cfg


def train_group(factories, runs, inputs, labels, scaling, partitions, fingerprint, **options):
    for args, cfg in runs:
        for name, factory in factories.items():
            print(f"Seed {args.seed} · {MODEL_NAMES[name]}", flush=True)
            metrics = exp.train_model(name, inputs, labels, partitions, scaling, args, cfg, fingerprint,
                                      model_factory=factory, **options)
            verify_predictions(args.results / name, metrics, partitions)
            print(f"Verified seed {args.seed} · {MODEL_NAMES[name]}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=exp.DEFAULT_AUDIO)
    parser.add_argument("--results", type=Path, default=CAMPAIGN)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    if args.check:
        smoke_test(device)
        return

    manifest, fingerprint = exp.read_split(exp.ROOT / "data" / "电机数据集划分_seed42.json")
    partitions = manifest["splits"]
    records = [row for split in exp.SPLITS for row in partitions[split]]
    sizes = [len(partitions[split]) for split in exp.SPLITS]
    runs = list(make_runs(device, fingerprint, args.results))

    exp.configure(42, device)
    feature_array = exp.prepare_features(records, args.source, fingerprint, exp.ROOT / "data", device, False)
    mel, labels, mean, std = exp.prepare_tensors(feature_array, records, sizes, device)
    del feature_array
    train_group(MEL_FACTORIES, runs, mel, labels, (mean, std), partitions, fingerprint)
    del mel, labels
    if device.type == "cuda":
        torch.cuda.empty_cache()

    raw, labels, scaling, example = prepare_waveforms(args.source, records, sizes, device)
    del example
    train_group(WAVE_FACTORIES, runs, raw, labels, scaling, partitions, fingerprint, normalizer_keys=WAVEFORM_KEYS)
    print("Verified all five baselines for three seeds.", flush=True)


if __name__ == "__main__":
    main()
