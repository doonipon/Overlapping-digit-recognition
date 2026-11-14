"""Manifest v1 validation and JSONL serialization."""
from __future__ import annotations
import json, math, os, re, tempfile
from pathlib import PurePosixPath
from typing import Iterable, Mapping
from overlap_digits.labels import encode_labels, normalize_labels

MANIFEST_FIELDS = ("schema_version","dataset_version","sample_id","split","domain","labels","class_id","digit_count","source_ids","source_group","seed","offsets","blend_mode","overlap_ratio","overlap_bin","overlap_pixels","config_id","image_path","label_status","exclusion_reason")

def _nonempty(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")

def _relative(value, field, nullable=False):
    if value is None and nullable:
        return
    _nonempty(value, field)
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or "\\" in value:
        raise ValueError(f"{field} must be a safe relative POSIX path")

def validate_manifest_record(record: Mapping) -> dict:
    if not isinstance(record, Mapping):
        raise TypeError("Manifest record must be a mapping")
    missing, extra = set(MANIFEST_FIELDS)-set(record), set(record)-set(MANIFEST_FIELDS)
    if missing: raise ValueError(f"missing fields: {sorted(missing)}")
    if extra: raise ValueError(f"unexpected fields: {sorted(extra)}")
    for key in ("schema_version","dataset_version","sample_id","config_id"):
        _nonempty(record[key], key)
    if record["schema_version"] != "1": raise ValueError("schema_version must be '1'")
    if record["split"] not in {"train","val","test"}: raise ValueError("invalid split")
    if record["domain"] not in {"synthetic","real"}: raise ValueError("invalid domain")
    labels = normalize_labels(record["labels"])
    if record["labels"] != labels: raise ValueError("labels must be sorted")
    if type(record["class_id"]) is not int or record["class_id"] != encode_labels(labels):
        raise ValueError("class_id must equal encode_labels(labels)")
    if type(record["digit_count"]) is not int or record["digit_count"] != len(labels):
        raise ValueError("digit_count must equal len(labels)")
    ids = record["source_ids"]
    if not isinstance(ids,list) or not ids: raise ValueError("source_ids must be a non-empty list")
    for sid in ids: _nonempty(sid,"source_ids item")
    _relative(record["config_id"],"config_id")
    _relative(record["image_path"],"image_path",nullable=True)
    if record["label_status"] not in {"pending","verified","excluded"}: raise ValueError("invalid label_status")
    if record["label_status"] == "excluded": _nonempty(record["exclusion_reason"],"exclusion_reason")
    elif record["exclusion_reason"] is not None: raise ValueError("exclusion_reason must be null unless excluded")
    if record["domain"] == "synthetic":
        expected_partition = "test" if record["split"] == "test" else "train"
        for sid in ids:
            if not re.fullmatch(r"mnist-(train|test)-(\\d{6,})", sid):
                raise ValueError("synthetic source_ids must use canonical MNIST IDs")
            if not sid.startswith(f"mnist-{expected_partition}-"):
                raise ValueError("synthetic source partition must match Manifest split")
        if len(ids) != len(labels): raise ValueError("synthetic source_ids count must equal digit_count")
        if len(ids)==2 and len(set(ids))!=2: raise ValueError("pair requires distinct source IDs")
        if record["source_group"] is not None: raise ValueError("synthetic source_group must be null")
        if type(record["seed"]) is not int or record["seed"]<0: raise ValueError("synthetic seed must be non-negative")
        offsets=record["offsets"]
        if not isinstance(offsets,list) or len(offsets)!=len(ids): raise ValueError("offsets must match source_ids")
        for point in offsets:
            if not isinstance(point,list) or len(point)!=2 or any(type(v)is not int or not 0<=v<=8 for v in point):
                raise ValueError("offsets must be integer [x,y] pairs in 0..8")
        if len(ids)==1:
            if any(record[k] is not None for k in ("blend_mode","overlap_ratio","overlap_bin","overlap_pixels")):
                raise ValueError("single synthetic pair fields must be null")
        else:
            if record["blend_mode"]!="sum_clip": raise ValueError("pair blend_mode must be sum_clip")
            ratio=record["overlap_ratio"]
            if isinstance(ratio,bool) or not isinstance(ratio,(int,float)) or not math.isfinite(ratio) or not 0<=ratio<=1:
                raise ValueError("overlap_ratio must be finite and in [0,1]")
            expected="none" if ratio==0 else "low" if ratio<=.15 else "medium" if ratio<=.35 else "high"
            if record["overlap_bin"]!=expected: raise ValueError("overlap_bin violates DATA.md thresholds")
            if type(record["overlap_pixels"]) is not int or record["overlap_pixels"]<0:
                raise ValueError("overlap_pixels must be non-negative integer")
    else:
        if len(ids)!=1: raise ValueError("real sample must have one source_id")
        if record["source_group"] is not None: _nonempty(record["source_group"],"source_group")
        if record["seed"] is not None or record["offsets"] is not None: raise ValueError("real seed and offsets must be null")
        if any(record[k] is not None for k in ("blend_mode","overlap_ratio","overlap_bin","overlap_pixels")):
            raise ValueError("real blend/overlap fields must be null")
        if record["image_path"] is None: raise ValueError("real sample requires image_path")
    return dict(record)

def write_manifest_jsonl(records: Iterable[Mapping], path: str) -> int:
    """Validate all records first, then atomically replace the JSONL file."""
    rows = [validate_manifest_record(raw) for raw in records]
    seen = set()
    for record in rows:
        key = (record["dataset_version"], record["sample_id"])
        if key in seen:
            raise ValueError(f"duplicate sample_id: {key}")
        seen.add(key)
    target = os.path.abspath(path)
    parent = os.path.dirname(target) or "."
    os.makedirs(parent, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=os.path.basename(target) + ".", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\\n") as handle:
            for record in rows:
                handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return len(rows)
