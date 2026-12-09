import argparse
import hashlib
import json
import random
import re
import struct
from collections import Counter, defaultdict
from pathlib import Path


SEED = 42
PARTITIONS = ("train", "validation", "test")
LABELS = {"OK": 0, "NG": 1}
FILE_NAME = re.compile(r"(.+)_\d{14}")
SAMPLE_COUNT = 192_000


def scan(dataset):
    records = []
    for label_name, label in LABELS.items():
        for path in sorted((dataset / label_name).glob("*.tdms")):
            match = FILE_NAME.fullmatch(path.stem)
            if not match:
                raise ValueError(f"Unexpected TDMS filename: {path.name}")
            with path.open("rb") as stream:
                signature, flags, version, segment_size, raw_offset = struct.unpack(
                    "<4sIIQQ", stream.read(28)
                )
                if (
                    (signature, flags, version) != (b"TDSm", 14, 4713)
                    or segment_size - raw_offset != SAMPLE_COUNT * 8
                    or segment_size + 28 != path.stat().st_size
                ):
                    raise ValueError(f"Unexpected TDMS layout: {path.name}")
                stream.seek(28 + raw_offset)
                waveform_hash = hashlib.file_digest(stream, "sha256").hexdigest()
            records.append(
                {
                    "path": path.relative_to(dataset).as_posix(),
                    "label": label,
                    "group": match[1],
                    "waveform_sha256": waveform_hash,
                }
            )
    if set(record["label"] for record in records) != set(LABELS.values()):
        raise ValueError("Both OK and NG are required")
    return records


def grouped_records(records):
    parents = {record["group"]: record["group"] for record in records}

    def root(node):
        while parents[node] != node:
            parents[node] = parents[parents[node]]
            node = parents[node]
        return node

    waveforms = {}
    for record in records:
        group = record["group"]
        first_group = waveforms.setdefault(record["waveform_sha256"], group)
        parents[root(group)] = root(first_group)

    groups = defaultdict(list)
    for record in records:
        groups[root(record["group"])].append(record)
    for group in groups.values():
        if len({row["label"] for row in group}) != 1:
            raise ValueError("A filename group or identical waveform has conflicting labels")
    return list(groups.values())


def make_partitions(records):
    rng = random.Random(SEED)
    partitions = {name: [] for name in PARTITIONS}
    groups = grouped_records(records)
    for label in LABELS.values():
        candidates = [group for group in groups if group[0]["label"] == label]
        rng.shuffle(candidates)
        candidates.sort(key=len, reverse=True)
        total = sum(map(len, candidates))
        train, validation = round(total * 0.70), round(total * 0.15)
        capacities = dict(zip(PARTITIONS, (train, validation, total - train - validation)))
        remaining = capacities.copy()
        for group in candidates:
            eligible = [name for name in PARTITIONS if remaining[name] >= len(group)]
            if not eligible:
                raise ValueError("Grouped records could not fit the requested split sizes")
            partition = max(eligible, key=lambda name: remaining[name] / capacities[name])
            partitions[partition].extend(group)
            remaining[partition] -= len(group)

    destinations = set()
    waveform_partition = {}
    group_partition = {}
    for partition, rows in partitions.items():
        rows.sort(key=lambda row: row["path"])
        for row in rows:
            if row["path"] in destinations:
                raise ValueError(f"Assigned twice: {row['path']}")
            destinations.add(row["path"])
            if waveform_partition.setdefault(row["waveform_sha256"], partition) != partition:
                raise ValueError("Identical waveforms appear in multiple partitions")
            if group_partition.setdefault(row["group"], partition) != partition:
                raise ValueError("A filename group appears in multiple partitions")
    if destinations != {row["path"] for row in records}:
        raise ValueError("Some source files are missing from the split")
    return partitions


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("dataset", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()

    records = scan(args.dataset)
    partitions = make_partitions(records)
    counts = {}
    for partition, rows in partitions.items():
        labels = Counter(row["label"] for row in rows)
        counts[partition] = {
            "total": len(rows),
            **{name: labels[label] for name, label in LABELS.items()},
        }
    manifest = {
        "schema_version": 1,
        "dataset": args.dataset.name,
        "seed": SEED,
        "requested_proportions": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "label_map": LABELS,
        "grouping": "Filename stem before the final underscore and 14-digit timestamp; identical raw sample streams are grouped together.",
        "waveform_hash": "SHA-256 of the little-endian float64 TDMS waveform bytes, excluding headers.",
        "counts": counts,
        "total": len(records),
        "splits": partitions,
    }
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(counts, indent=2))
    print(f"Files: {len(records)}, filename groups: {len({r['group'] for r in records})}, unique waveforms: {len({r['waveform_sha256'] for r in records})}")


if __name__ == "__main__":
    main()

