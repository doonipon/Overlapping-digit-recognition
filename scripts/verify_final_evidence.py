"""Verify the checked-in final evidence and recompute the official metrics."""
import hashlib
import json
from pathlib import Path

from overlap_digits.metrics import all_label_accuracy, digit_count_accuracy
from overlap_digits.predictions import load_evaluation_manifest, read_prediction_csv

EVIDENCE = Path(__file__).resolve().parents[1] / "docs/evidence/final"
MODELS = ("E0", "E1", "E2")
SPLITS = {
    "synthetic_val": (3250, "val", "p04-mnist-39000-v1", ((1982,3129),(1659,3073),(1864,3149))),
    "real_dev": (100, "val", "real-v2", ((40,71),(50,76),(50,74))),
    "synthetic_test": (3250, "test", "p04-mnist-39000-v1", ((1959,3118),(1591,3068),(1773,3147))),
    "real_test": (50, "test", "real-v2", ((11,36),(17,37),(19,37))),
}

def hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def verify_files():
    ledger = EVIDENCE / "SHA256SUMS"
    entries = {}
    for line in ledger.read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        if name in entries:
            raise ValueError(f"Duplicate evidence entry: {name}")
        entries[name] = expected
    actual = {p.relative_to(EVIDENCE).as_posix() for p in EVIDENCE.rglob("*")
              if p.is_file() and p != ledger}
    if actual != set(entries):
        raise ValueError("Unexpected or missing file in final evidence")
    for name, expected in entries.items():
        if hash_file(EVIDENCE / name) != expected:
            raise ValueError(f"Evidence SHA-256 mismatch: {name}")
    return len(entries)

def group(record):
    labels = record["labels"]
    if len(labels) == 1:
        return "single"
    return "double_same" if labels[0] == labels[1] else "double_diff"

def measure(rows, stored):
    true = [r["true_class_id"] for r in rows]
    pred = [r["pred_class_id"] for r in rows]
    status = [r["status"] for r in rows]
    n = len(rows)
    whole = all_label_accuracy(true, pred, status) if n else None
    count = digit_count_accuracy(true, pred, status) if n else None
    checks = {
        "N": n, "error_count": status.count("error"),
        "all_label_accuracy": whole, "digit_count_accuracy": count,
        "all_label_correct": round(n * whole) if n else 0,
        "digit_count_correct": round(n * count) if n else 0,
    }
    if any(stored[key] != value for key, value in checks.items()):
        raise ValueError(f"Stored metrics disagree with Prediction CSV: {checks}")
    if (stored["all_label_incorrect"], stored["digit_count_incorrect"]) != (
        n - checks["all_label_correct"], n - checks["digit_count_correct"]
    ):
        raise ValueError("Incorrect counts disagree with Prediction CSV")
    return checks["all_label_correct"], checks["digit_count_correct"]

def main():
    files_checked = verify_files()
    root = EVIDENCE / "evaluation"
    metrics = json.loads((root / "metrics.json").read_bytes())
    rows_checked = 0
    for split, (count, split_id, version, expected_by_model) in SPLITS.items():
        manifest = load_evaluation_manifest(
            root / "manifests" / f"{split}.jsonl",
            expected_sha256=metrics[split]["E0"]["manifest_sha256"],
            dataset_version=version, split=split_id,
        )
        by_id = {r["sample_id"]: r for r in manifest.records()}
        for model, expected in zip(MODELS, expected_by_model):
            report = metrics[split][model]
            assert manifest.sha256 == report["manifest_sha256"]
            rows = read_prediction_csv(
                root / "predictions" / report["prediction_csv"], manifest,
                run_id=f"final-20261206-{model}-{split}",
            )
            assert len(rows) == count and measure(rows, report["overall"]) == expected
            rows_checked += len(rows)
            for key, result in report["groups"].items():
                measure([r for r in rows if group(by_id[r["sample_id"]]) == key], result)
            for key, result in report["overlap"].items():
                measure([r for r in rows if by_id[r["sample_id"]]["overlap_bin"] == key], result)
    print(f"PASS {files_checked} SHA-256, 12 Prediction CSV, {rows_checked} rows")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run the evidence checker without Python -O")
    main()
