"""Dataset-wide integrity checks, reproducibility helpers and reports for P02."""
from __future__ import annotations
import hashlib, json, os, shutil, tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Mapping
import numpy as np
from .generator import GeneratorConfig, reconstruct_synthetic_sample
from .manifest import validate_manifest_record, write_manifest_jsonl

SPLITS=("train","val","test")

def resolve_config_path(config_id: str, dataset_root: str | Path | None=None, *,
                       manifest_path: str | Path | None=None,
                       repo_root: str | Path | None=None) -> Path:
    """Resolve config_id relative to the directory containing its manifest.

    dataset_root is a backwards-compatible alias for the manifest directory.
    """
    if manifest_path is not None:
        if dataset_root is not None:
            raise ValueError("pass either dataset_root or manifest_path, not both")
        manifest_dir = Path(manifest_path).resolve().parent
    elif dataset_root is not None:
        manifest_dir = Path(dataset_root).resolve()
    else:
        raise ValueError("dataset_root or manifest_path is required")
    relative = Path(config_id)
    if relative.is_absolute() or ".." in relative.parts or "\\" in config_id:
        raise ValueError("config_id must be a safe relative path from the manifest directory")
    candidate = (manifest_dir / relative).resolve()
    if candidate.is_relative_to(manifest_dir) and candidate.is_file():
        return candidate
    if repo_root is not None:
        repo = Path(repo_root).resolve()
        fallback = (repo / relative).resolve()
        if fallback.is_relative_to(repo) and fallback.is_file():
            return fallback
    raise FileNotFoundError(f"Cannot resolve {config_id!r} relative to manifest directory {manifest_dir}")


def load_record_config(record: Mapping, dataset_root: str | Path | None=None, *,
                       manifest_path: str | Path | None=None,
                       repo_root: str | Path | None=None) -> GeneratorConfig:
    validated = validate_manifest_record(record)
    path = resolve_config_path(validated["config_id"], dataset_root,
                               manifest_path=manifest_path, repo_root=repo_root)
    config = GeneratorConfig.from_json(str(path))
    if config.config_id != validated["config_id"] or config.dataset_version != validated["dataset_version"]:
        raise ValueError("resolved config does not match Manifest config_id/dataset_version")
    return config


def image_sha256(image: np.ndarray) -> str:
    array=np.ascontiguousarray(np.asarray(image,dtype=np.float32))
    if not np.isfinite(array).all(): raise ValueError("image contains non-finite values")
    h=hashlib.sha256(); h.update(json.dumps(list(array.shape),separators=(",",":")).encode("ascii")); h.update(array.tobytes())
    return h.hexdigest()

def verify_reconstruction(source_lookup: Mapping, record: Mapping, original_image: np.ndarray,
                          dataset_root: str | Path | None=None, *,
                          manifest_path: str | Path | None=None,
                          split_registry: Mapping[str, Iterable[str]] | None=None,
                          repo_root: str | Path | None=None) -> dict:
    validated = validate_manifest_record(record)
    if split_registry is not None:
        allowed = set(split_registry.get(validated["split"], ()))
        missing = set(validated["source_ids"]) - allowed
        if missing:
            raise ValueError(f"source IDs are not members of split {validated['split']}: {sorted(missing)}")
    config = load_record_config(validated, dataset_root,
                                manifest_path=manifest_path, repo_root=repo_root)
    rebuilt = reconstruct_synthetic_sample(source_lookup, validated, config=config)
    expected = image_sha256(original_image)
    actual = image_sha256(rebuilt)
    return {"sample_id":validated["sample_id"],"expected_sha256":expected,
            "reconstructed_sha256":actual,"matches":expected==actual}


def _manifest_fingerprint(rows: Iterable[Mapping]) -> str:
    canonical = [json.dumps(dict(row), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                 for row in rows]
    payload = ("\n".join(sorted(canonical)) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def assert_split_stability(records: Iterable[Mapping], expected_fingerprints: Mapping[str, str]) -> dict:
    """Verify val/test manifests remain byte-semantically stable against locked hashes."""
    rows = [validate_manifest_record(row) for row in records]
    actual = {split: _manifest_fingerprint([r for r in rows if r["split"] == split])
              for split in SPLITS}
    for split in ("val", "test"):
        expected = expected_fingerprints.get(split)
        if not isinstance(expected, str) or not expected:
            raise ValueError(f"missing locked {split} fingerprint")
        if actual[split] != expected:
            raise ValueError(f"{split} manifest changed from its locked fingerprint")
    return actual


def audit_manifests(manifests: Mapping[str, Iterable[Mapping]]) -> dict:
    """Audit several split manifests together as one dataset version."""
    if not isinstance(manifests, Mapping) or not manifests:
        raise ValueError("manifests must map split names to record iterables")
    unknown = set(manifests) - set(SPLITS)
    if unknown:
        raise ValueError(f"unknown manifest splits: {sorted(unknown)}")
    rows = []
    for split, records in manifests.items():
        for record in records:
            validated = validate_manifest_record(record)
            if validated["split"] != split:
                raise ValueError(f"record {validated['sample_id']} is in {split} manifest but declares {validated['split']}")
            rows.append(validated)
    return audit_dataset(rows)


def audit_dataset(records: Iterable[Mapping]) -> dict:
    """Validate every Manifest row and reject source/source_group leakage across splits."""
    rows=[validate_manifest_record(row) for row in records]
    versions = {row["dataset_version"] for row in rows}
    if len(versions) > 1:
        raise ValueError(f"all split manifests must share dataset_version: {sorted(versions)}")
    sample_ids=set(); source_splits=defaultdict(set); group_splits=defaultdict(set)
    source_uses=Counter(); class_counts=Counter(); split_counts=Counter()
    digit_counts=Counter(); type_counts=Counter(); overlap_counts=Counter(); groups=set()
    for row in rows:
        key=row["sample_id"]
        if key in sample_ids: raise ValueError(f"duplicate sample_id across dataset manifests: {key}")
        sample_ids.add(key); split=row["split"]; split_counts[split]+=1
        class_counts[(split,row["class_id"])]+=1; digit_counts[(split,row["digit_count"])]+=1
        labels=row["labels"]; kind="single" if len(labels)==1 else ("double_same" if labels[0]==labels[1] else "double_diff")
        type_counts[(split,kind)]+=1
        if len(labels)==2: overlap_counts[(split,row["overlap_bin"])]+=1
        for source_id in row["source_ids"]:
            source_splits[source_id].add(split); source_uses[source_id]+=1
        group=row.get("source_group")
        if group is not None: group_splits[group].add(split); groups.add(group)
    leaked={k:sorted(v) for k,v in source_splits.items() if len(v)>1}
    leaked_groups={k:sorted(v) for k,v in group_splits.items() if len(v)>1}
    if leaked: raise ValueError(f"source leakage across splits: {leaked}")
    if leaked_groups: raise ValueError(f"source_group leakage across splits: {leaked_groups}")
    def report(counter,keys):
        return {s:{str(k):counter[(s,k)] for k in keys} for s in SPLITS}
    return {
        "schema_version":"1","total_samples":len(rows),
        "split_counts":{s:split_counts[s] for s in SPLITS},
        "class_counts_65":report(class_counts,range(65)),
        "digit_count_counts":report(digit_counts,(1,2)),
        "sample_type_counts":report(type_counts,("single","double_diff","double_same")),
        "overlap_bin_counts_pairs_only":report(overlap_counts,("none","low","medium","high")),
        "unique_source_count":len(source_uses),
        "source_reuse_count":sum(1 for n in source_uses.values() if n>1),
        "source_reuse_max":max(source_uses.values(),default=0),
        "source_group_count":len(groups),"source_leakage_count":0,"source_group_leakage_count":0,
        "split_manifest_sha256": {
            split: _manifest_fingerprint([r for r in rows if r["split"] == split])
            for split in SPLITS
        },
    }

def write_dataset_artifacts(records: Iterable[Mapping], output_dir: str | Path, config_path: str | Path,
                            *, manifest_name: str="manifest.jsonl") -> dict:
    """Validate, audit, bundle config beside the manifest, then publish artifacts."""
    rows=[validate_manifest_record(r) for r in records]
    report=audit_dataset(rows)
    out=Path(output_dir).resolve(); out.mkdir(parents=True,exist_ok=True)
    src=Path(config_path).resolve(); config_data=json.loads(src.read_text(encoding="utf-8"))
    config_id=config_data.get("config_id")
    if not isinstance(config_id,str) or Path(config_id).is_absolute() or ".." in Path(config_id).parts or "\\" in config_id:
        raise ValueError("unsafe config_id in config file")
    versions = {row["dataset_version"] for row in rows}
    record_configs = {row["config_id"] for row in rows}
    if len(versions) > 1 or (versions and config_data.get("dataset_version") not in versions):
        raise ValueError("config dataset_version does not match manifest records")
    if record_configs and record_configs != {config_id}:
        raise ValueError("all manifest records must reference the bundled config_id")
    relative_manifest = Path(manifest_name)
    if relative_manifest.is_absolute() or ".." in relative_manifest.parts or "\\" in manifest_name:
        raise ValueError("manifest_name must be a safe relative path under output_dir")
    manifest=out/relative_manifest
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest_dir=manifest.parent.resolve()
    dst=(manifest_dir/config_id).resolve()
    if not dst.is_relative_to(manifest_dir): raise ValueError("config_id escapes manifest directory")
    dst.parent.mkdir(parents=True,exist_ok=True)
    source_bytes = src.read_bytes()
    if dst.exists():
        if dst.read_bytes() != source_bytes:
            raise ValueError("refusing to overwrite immutable dataset config with different contents")
    else:
        fd_config, tmp_config = tempfile.mkstemp(prefix=dst.name+".", suffix=".tmp", dir=dst.parent)
        try:
            with os.fdopen(fd_config, "wb") as handle:
                handle.write(source_bytes); handle.flush(); os.fsync(handle.fileno())
            os.replace(tmp_config, dst)
        except Exception:
            try: os.unlink(tmp_config)
            except FileNotFoundError: pass
            raise
    fd,tmp=tempfile.mkstemp(prefix=manifest.name+".",suffix=".tmp",dir=manifest.parent); os.close(fd)
    try:
        write_manifest_jsonl(rows,tmp)
        with open(tmp,"r+b") as handle:
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp,manifest)
    except Exception:
        try: os.unlink(tmp)
        except FileNotFoundError: pass
        raise
    report["manifest_sha256"]=hashlib.sha256(manifest.read_bytes()).hexdigest()
    report_path=out/"report.json"; fd,tmp_report=tempfile.mkstemp(prefix="report.",suffix=".tmp",dir=out)
    try:
        with os.fdopen(fd,"w",encoding="utf-8",newline="\n") as handle:
            json.dump(report,handle,ensure_ascii=False,indent=2,sort_keys=True); handle.write("\n"); handle.flush(); os.fsync(handle.fileno())
        os.replace(tmp_report,report_path)
    except Exception:
        try: os.unlink(tmp_report)
        except FileNotFoundError: pass
        raise
    return report
