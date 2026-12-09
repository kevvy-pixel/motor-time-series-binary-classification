import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import to_hex


SAMPLE = "T16245CB2226006010517421260665_20260417151644.tdms"
LEVELS = 41


def extract(project):
    sys.path.insert(0, str(project / "code"))
    from plot_cnn_input import get_input
    from run_experiment import DEFAULT_AUDIO, read_audio

    record, _, features = get_input(SAMPLE)
    waveform = read_audio(DEFAULT_AUDIO, record).reshape(-1, 160)
    mel = features[0, ::-1, :]
    if mel.shape != (128, 396):
        raise ValueError("Unexpected input geometry")
    peak = math.ceil(float(np.max(np.abs(waveform))) / .05) * .05
    limit = math.ceil(float(np.max(np.abs(mel))))
    color_map = colormaps["RdBu_r"]
    shades = [to_hex(color_map(t)) for t in np.linspace(0, 1, LEVELS)]
    run_groups = [[] for _ in shades]
    indices = np.round((mel + limit) / (2 * limit) * (LEVELS - 1)).astype(int)
    for y, row in enumerate(indices):
        breaks = [0, *(np.flatnonzero(np.diff(row)) + 1).tolist(), len(row)]
        for a, b in zip(breaks, breaks[1:]):
            run_groups[row[a]].append([y, a, b])
    return {
        "sample": record["path"],
        "waveform": np.column_stack((waveform.min(axis=1), waveform.max(axis=1))).tolist(),
        "peak": round(peak, 6),
        "spectrogram": {
            "rows": mel.shape[0],
            "cols": mel.shape[1],
            "limit": limit,
            "palette": shades,
            "runs": run_groups,
        },
    }


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("project", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    payload = extract(args.project)
    args.output.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()

