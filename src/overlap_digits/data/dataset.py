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

def resolve_config_path(config_id: str, dataset_root: str | Path, *, repo_root: str | Path | None=None) -> Path:
    """Resolve config from the portable dataset bundle, then optionally the repository."""
    root=Path(dataset_root).resolve()
    candidate=(root/config_id).resolve()
    if candidate.is_relative_to(root) and candidate.is_file(): return candidate
    if repo_root is not None:
        repo=Path(repo_root).resolve(); candidate=(repo/config_id).resolve()
        if candidate.is_relative_to(repo) and candidate.is_file(): return candidate
    raise FileNotFoundError(f"Cannot resolve {config_id!r} under dataset_root={root} or repo_root={repo_root}")

def load_record_config(record: Mapping, dataset_root: str | Path, *, repo_root: str | Path | None=None) -> GeneratorConfig:
    path=resolve_config_path(record["config_id"],dataset_root,repo_root=repo_root)
    config=GeneratorConfig.from_json(str(path))
    if config.config_id != record["config_id"] or config.dataset_version != record["dataset_version"]:
        raise ValueError("resolved config does not match Manifest config_id/dataset_version")
    return config

def image_sha256(image: np.ndarray) -> str:
    array=np.ascontiguousarray(np.asarray(image,dtype=np.float32))
    if not np.isfinite(array).all(): raise ValueError("image contains non-finite values")
    h=hashlib.sha256(); h.update(json.dumps(list(array.shape),separators=(",",":")).encode("ascii")); h.update(array.tobytes())
    return h.hexdigest()

def verify_reconstruction(source_lookup: Mapping, record: Mapping, original_image: np.ndarray,
                          dataset_root: str | Path, *, repo_root: str | Path | None=None) -> dict:
    config=load_record_config(record,dataset_root,repo_root=repo_root)
    rebuilt=reconstruct_synthetic_sample(source_lookup,record,config=config)
    expected=image_sha256(original_image); actual=image_sha256(rebuilt)
    return {"sample_id":record["sample_id"],"expected_sha256":expected,
            "reconstructed_sha256":actual,"matches":expected==actual}

def audit_dataset(records: Iterable[Mapping]) -> dict:
    """Validate every Manifest row and reject source/source_group leakage across splits."""
    rows=[validate_manifest_record(row) for row in records]
    sample_ids=set(); source_splits=defaultdict(set); group_splits=defaultdict(set)
    source_uses=Counter(); class_counts=Counter(); split_counts=Counter()
    digit_counts=Counter(); type_counts=Counter(); overlap_counts=Counter(); groups=set()
    for row in rows:
        key=(row["dataset_version"],row["sample_id"])
        if key in sample_ids: raise ValueError(f"duplicate sample_id: {key}")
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
    }

def write_dataset_artifacts(records: Iterable[Mapping], output_dir: str | Path, config_path: str | Path,
                            *, manifest_name: str="manifest.jsonl") -> dict:
    """Validate, audit, bundle config, then atomically publish Manifest and report."""
    rows=[validate_manifest_record(r) for r in records]
    report=audit_dataset(rows)
    out=Path(output_dir).resolve(); out.mkdir(parents=True,exist_ok=True)
    src=Path(config_path).resolve(); config_data=json.loads(src.read_text(encoding="utf-8"))
    config_id=config_data.get("config_id")
    if not isinstance(config_id,str) or Path(config_id).is_absolute() or ".." in Path(config_id).parts:
        raise ValueError("unsafe config_id in config file")
    dst=(out/config_id).resolve()
    if not dst.is_relative_to(out): raise ValueError("config_id escapes output directory")
    dst.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(src,dst)
    manifest=out/manifest_name
    fd,tmp=tempfile.mkstemp(prefix=manifest.name+".",suffix=".tmp",dir=out); os.close(fd)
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
        with os.fdopen(fd,"w",encoding="utf-8",newline="\\n") as handle:
            json.dump(report,handle,ensure_ascii=False,indent=2,sort_keys=True); handle.write("\\n"); handle.flush(); os.fsync(handle.fileno())
        os.replace(tmp_report,report_path)
    except Exception:
        try: os.unlink(tmp_report)
        except FileNotFoundError: pass
        raise
    return report
