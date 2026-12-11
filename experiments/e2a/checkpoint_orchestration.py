"""Kaggle private checkpoint orchestration for isolated E2-A/B/C/D/E runs."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
import re
import time
from typing import Any
import uuid

from experiments.e1.kaggle_training import (
    download_latest_snapshot,
    inspect_checkpoint_sink_for_new_run,
    probe_checkpoint_sink,
    sha256_file,
    verify_private_dataset_metadata,
)


def verify_checkpoint_sink_init_metadata(path: str | Path, expected_handle: str) -> dict[str, Any]:
    """Validate the Kaggle dataset-metadata.json needed to create the private sink."""
    metadata_path = Path(path)
    if metadata_path.is_symlink() or not metadata_path.is_file():
        raise ValueError("Checkpoint sink dataset-metadata.json missing or linked")
    value = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict) or value.get("id") != expected_handle:
        raise ValueError("Checkpoint sink metadata id does not match the pinned handle")
    title = value.get("title")
    if not isinstance(title, str) or not 6 <= len(title) <= 50:
        raise ValueError("Checkpoint sink metadata title is invalid")
    licenses = value.get("licenses")
    if not isinstance(licenses, list) or len(licenses) != 1 or licenses[0] != {"name": "other"}:
        raise ValueError("Checkpoint sink metadata must declare exactly one supported license")
    return value


def safe_exception_summary(exc: BaseException) -> dict[str, str]:
    """Keep useful failure type/message while removing common credential forms."""
    message = str(exc)[:500]
    message = re.sub(r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s,;]+", r"\1[REDACTED]", message)
    message = re.sub(r"(?i)((?:api[_ -]?key|token|secret)\s*[:=]\s*)[^\s,;]+", r"\1[REDACTED]", message)
    message = re.sub(r"(?i)(kaggle\.json[^\n]*)", "[KAGGLE CREDENTIAL PATH REDACTED]", message)
    message = re.sub(r"(?i)(KAGGLE_(?:USERNAME|KEY)\s*[=:]\s*)[^\s,;]+", r"\1[REDACTED]", message)
    message = re.sub(r"(?i)(hf_[A-Za-z0-9]{8,}|KGAT_[A-Za-z0-9_-]{8,})", "[REDACTED]", message)
    return {"exception_type": type(exc).__name__, "message": message}


def classify_kaggle_error(exc: BaseException) -> str:
    text = str(exc).lower()
    code = getattr(getattr(exc, "response", None), "status_code", None)
    if code in (401, 403) or "unauthorized" in text or "forbidden" in text:
        return "AUTH_OR_PRIVATE_PERMISSION"
    if code == 404 or "not found" in text or "does not exist" in text:
        return "DATASET_NOT_FOUND"
    if code == 429 or "rate limit" in text or "too many requests" in text:
        return "RATE_LIMIT"
    if isinstance(exc, (TimeoutError, ConnectionError)) or "timed out" in text or "connection" in text:
        return "NETWORK"
    if "checksum" in text or "sha-256" in text or "sha256" in text:
        return "INTEGRITY"
    if "processing" in text or "not ready" in text:
        return "EVENTUAL_CONSISTENCY"
    return "OTHER"


def training_output_path(output_root: str | Path, mode: str, run_id: str, *, nonce: str | None = None) -> Path:
    """Return a collision-safe output path; resume always restores into a new directory."""
    if mode not in {"new", "resume"}:
        raise ValueError("Training output mode must be new or resume")
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}", run_id):
        raise ValueError("Unsafe run_id")
    root = Path(output_root)
    base = root / run_id
    if mode == "new":
        if base.exists() or base.is_symlink():
            raise FileExistsError("New-run output already exists; choose a new RUN_ID")
        return base
    token = nonce or uuid.uuid4().hex
    if not re.fullmatch(r"[A-Za-z0-9_-]{8,64}", token):
        raise ValueError("Unsafe resume output nonce")
    parent = root / f"{run_id}--resume-{token}"
    candidate = parent / run_id
    if parent.exists() or parent.is_symlink() or candidate.exists() or candidate.is_symlink():
        raise FileExistsError("Resume output collision; retry with a fresh nonce")
    return candidate


def require_matching_preflight(
    report: Any, *, mode: str, handle: str, run_id: str, manifest_sha256: str,
    config_sha256: str, source_sha256: str,
) -> dict[str, Any]:
    """Bind a training launch to the explicit sink preflight from this input identity."""
    expected = {
        "status": "PASS", "mode": mode, "handle": handle, "run_id": run_id,
        "manifest_sha256": manifest_sha256, "config_sha256": config_sha256,
        "source_tree_sha256": source_sha256,
        "training_started": False,
    }
    if not isinstance(report, dict) or any(report.get(k) != v for k, v in expected.items()):
        raise ValueError("Checkpoint preflight missing, stale, or does not match this run")
    if mode == "new" and not isinstance(report.get("storage_probe"), dict):
        raise ValueError("New-run checkpoint preflight has no verified storage probe")
    if mode == "resume" and report.get("upload_performed") is not False:
        raise ValueError("Resume preflight must be read-only")
    return report


def verify_snapshot_validation(snapshot: Path, receipt: dict[str, Any]) -> None:
    """Reject an old best-validation report observed while an epoch is saved."""
    history = json.loads((snapshot / "history.json").read_text(encoding="utf-8"))
    report = json.loads((snapshot / "best_validation.json").read_text(encoding="utf-8"))
    best = [row for row in history if row["epoch"] == receipt["best_epoch"]]
    if len(best) != 1 or best[0]["validation"] != report.get("overall"):
        raise ValueError("Snapshot best_validation.json does not match the best epoch history")


def verify_kaggle_api_contract(api: Any) -> dict[str, str]:
    """Fail closed unless installed Kaggle API exposes the 2.0.2 call contract."""
    required = {
        "authenticate": set(),
        "dataset_metadata": {"dataset", "path"},
        "dataset_status": {"dataset"},
        "dataset_download_files": {"dataset", "path", "force", "quiet", "unzip"},
    }
    found = {}
    for method_name, required_parameters in required.items():
        method = getattr(api, method_name, None)
        if not callable(method):
            raise TypeError(f"Kaggle API 2.0.2 method unavailable: {method_name}")
        parameters = set(inspect.signature(method).parameters)
        if not required_parameters.issubset(parameters):
            missing = sorted(required_parameters - parameters)
            raise TypeError(f"Kaggle API 2.0.2 contract mismatch for {method_name}: {missing}")
        found[method_name] = str(inspect.signature(method))
    return found


def kaggle_sink_state_info(api: Any, handle: str, metadata_scratch: str | Path) -> dict[str, Any]:
    """Read current metadata/status through authenticated Kaggle API; never logs metadata."""
    if not isinstance(handle, str) or handle.count("/") != 1:
        raise ValueError("Checkpoint sink handle must be owner/slug")
    root = Path(metadata_scratch)
    if root.exists() or root.is_symlink():
        raise FileExistsError("Refusing to reuse Kaggle metadata scratch directory")
    root.mkdir(parents=True, exist_ok=False)
    try:
        metadata_path = Path(api.dataset_metadata(handle, str(root)))
        if (metadata_path.is_symlink() or not metadata_path.is_file()
                or not metadata_path.resolve().is_relative_to(root.resolve())):
            raise ValueError("Kaggle API metadata response is missing or linked")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
        verify_private_dataset_metadata(metadata)
        inner = metadata.get("info", metadata)
        owner, slug = handle.split("/")
        reported_owner = inner.get("ownerSlug", inner.get("owner_slug"))
        reported_slug = inner.get("datasetSlug", inner.get("dataset_slug"))
        reported_id = inner.get("id")
        if ((reported_owner is not None and reported_owner != owner)
                or (reported_slug is not None and reported_slug != slug)
                or (isinstance(reported_id, str) and "/" in reported_id and reported_id != handle)):
            raise ValueError("Kaggle checkpoint metadata owner/slug mismatch")
        status = api.dataset_status(handle)
        return {"metadata": metadata, "status": status}
    finally:
        import shutil
        shutil.rmtree(root, ignore_errors=True)


def _verify_resume_receipt(receipt: dict[str, Any], *, run_id: str, manifest_sha256: str,
                           config_sha256: str, source_sha256: str) -> dict[str, Any]:
    expected = {
        "run_id": run_id,
        "manifest_sha256": manifest_sha256,
        "config_sha256": config_sha256,
        "source_tree_sha256": source_sha256,
    }
    mismatches = [key for key, value in expected.items() if receipt.get(key) != value]
    if mismatches:
        raise ValueError("Resume checkpoint identity mismatch: " + ", ".join(mismatches))
    return receipt


def preflight_checkpoint_sink(
    *,
    handle: str,
    mode: str,
    run_id: str,
    manifest_sha256: str,
    config_sha256: str,
    source_sha256: str,
    upload: Any,
    download: Any,
    state_info: Any,
    scratch_root: str | Path,
    attempts: int = 8,
    sleep_fn: Any = time.sleep,
) -> dict[str, Any]:
    """Test a private sink before training; new mode probes, resume mode only reads."""
    if mode not in {"new", "resume"}:
        raise ValueError("Checkpoint preflight mode must be new or resume")
    if not handle or handle.count("/") != 1 or not run_id:
        raise ValueError("Checkpoint preflight requires owner/slug and run_id")
    root = Path(scratch_root)
    if root.exists() or root.is_symlink():
        raise FileExistsError("Refusing to reuse checkpoint preflight scratch")
    root.mkdir(parents=True, exist_ok=False)
    try:
        if mode == "new":
            inspection = inspect_checkpoint_sink_for_new_run(
                handle=handle, run_id=run_id, download=download, state_info=state_info,
                scratch_root=root / "inspect", attempts=attempts, sleep_fn=sleep_fn,
            )
            probe_started = time.perf_counter()
            probe = probe_checkpoint_sink(
                handle=handle, run_id=run_id, upload=upload, download=download,
                state_info=state_info, scratch_root=root / "probe", attempts=attempts,
                sleep_fn=sleep_fn,
            )
            probe_elapsed = time.perf_counter() - probe_started
            return {
                "status": "PASS",
                "mode": mode,
                "handle": handle,
                "run_id": run_id,
                "manifest_sha256": manifest_sha256,
                "config_sha256": config_sha256,
                "source_tree_sha256": source_sha256,
                "sink_inspection": inspection,
                "storage_probe": probe,
                "sink_probe_seconds": probe_elapsed,
                "remote_version_policy": "unversioned Kaggle API handle + force=True + unique destination; latest at request time",
                "training_started": False,
            }

        readback_started = time.perf_counter()
        destination = root / "snapshot"
        receipt = download_latest_snapshot(
            handle=handle, download=download, state_info=state_info,
            destination=destination, scratch_root=root / "readback",
            attempts=attempts, sleep_fn=sleep_fn,
        )
        verified = _verify_resume_receipt(
            receipt, run_id=run_id, manifest_sha256=manifest_sha256,
            config_sha256=config_sha256, source_sha256=source_sha256,
        )
        readback_elapsed = time.perf_counter() - readback_started
        return {
            "status": "PASS",
            "mode": mode,
            "handle": handle,
            "run_id": run_id,
            "manifest_sha256": manifest_sha256,
            "config_sha256": config_sha256,
            "source_tree_sha256": source_sha256,
            "resume_epoch": verified["epoch"],
            "resume_receipt_sha256": sha256_file(destination / "checkpoint_receipt.json"),
            "sink_status": verified["sink_status"],
            "readback_attempts": verified["readback_attempts"],
            "resume_readback_seconds": readback_elapsed,
            "remote_version_policy": "unversioned Kaggle API handle + force=True + unique destination; latest at request time",
            "training_started": False,
            "upload_performed": False,
        }
    finally:
        import shutil
        shutil.rmtree(root, ignore_errors=True)

