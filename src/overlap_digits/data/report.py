"""Dataset statistics and integrity evidence for P02."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Iterable, Mapping

from overlap_digits.labels import CLASS_COUNT, encode_labels
from .split import assert_no_source_leakage


def build_dataset_report(records: Iterable[Mapping]) -> dict:
    """Build deterministic counts for split, all 65 classes, sample types and overlap."""
    rows = [dict(row) for row in records]
    assert_no_source_leakage(rows)
    split_counts = Counter(row["split"] for row in rows)
    class_counts = {str(class_id): 0 for class_id in range(CLASS_COUNT)}
    digit_count = Counter()
    sample_types = Counter()
    overlap_bins = Counter()
    source_uses = Counter()
    for row in rows:
        class_id = encode_labels(row["labels"])
        class_counts[str(class_id)] += 1
        digit_count[str(row["digit_count"])] += 1
        if row["digit_count"] == 1:
            sample_types["single"] += 1
        elif row["labels"][0] == row["labels"][1]:
            sample_types["pair_same_label"] += 1
        else:
            sample_types["pair_different_labels"] += 1
        if row["domain"] == "synthetic" and row["digit_count"] == 2:
            overlap_bins[row["overlap_bin"]] += 1
        for source_id in row["source_ids"]:
            source_uses[source_id] += 1
    return {
        "report_version": "1",
        "dataset_version": rows[0]["dataset_version"] if rows else None,
        "total_samples": len(rows),
        "split_counts": {name: split_counts.get(name, 0) for name in ("train", "val", "test")},
        "digit_count": {name: digit_count.get(name, 0) for name in ("1", "2")},
        "class_counts_65": class_counts,
        "sample_types": {name: sample_types.get(name, 0) for name in
                         ("single", "pair_different_labels", "pair_same_label")},
        "pair_overlap_bins": {name: overlap_bins.get(name, 0) for name in
                              ("none", "low", "medium", "high")},
        "unique_source_count": len(source_uses),
        "source_reuse": {
            "sources_used_once": sum(count == 1 for count in source_uses.values()),
            "sources_used_multiple_times": sum(count > 1 for count in source_uses.values()),
            "max_uses_per_source": max(source_uses.values(), default=0),
        },
    }


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_dataset_report(records: Iterable[Mapping], manifest_path: str | Path,
                         output_path: str | Path) -> dict:
    """Write a UTF-8 JSON report and include the exact manifest SHA-256."""
    rows = [dict(row) for row in records]
    report = build_dataset_report(rows)
    report["manifest_sha256"] = sha256_file(manifest_path)
    report["manifest_path"] = Path(manifest_path).name
    with open(output_path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    return report
