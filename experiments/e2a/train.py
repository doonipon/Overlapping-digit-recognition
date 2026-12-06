"""Shared E2-A/B/C/D/E launcher: reuse E1 model/loss/validation with pinned experiment overrides."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
from pathlib import PurePosixPath
import stat
import sys
import time
import uuid
import zipfile

import torch
from torch.utils.data import DataLoader

from .sampling import expected_draw_distribution, make_sampler, summarize_rows


def fresh_kaggle_api_download(api, handle, output_dir):
    """Download the current remote Dataset version directly into a new directory.

    KaggleHub may resolve a Kaggle Notebook download to its read-only
    ``/kaggle/input`` mount even when ``output_dir`` and ``force_download`` are
    supplied. The Kaggle API accepts an explicit destination and ``force=True``;
    this avoids that mount and any shared KaggleHub cache. Callers still verify
    the receipt and every snapshot checksum after the download.
    """
    target = Path(output_dir)
    if target.exists() or target.is_symlink():
        raise RuntimeError("Refusing to reuse a checkpoint read-back directory")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.mkdir(parents=False, exist_ok=False)
    # Dataset handle without a version resolves to the latest remote version.
    # Force bypasses local-current checks; path isolates each poll from prior data.
    # Download the archive without Kaggle's implicit extraction so we can reject
    # path traversal, duplicate members and links before writing any entry.
    api.dataset_download_files(handle, path=str(target), force=True, quiet=True, unzip=False)
    if target.is_symlink() or not target.is_dir():
        raise ValueError("Kaggle API did not populate the unique read-back directory")
    archives = [path for path in target.iterdir() if path.is_file() and not path.is_symlink()
                and path.suffix.lower() == ".zip"]
    other = [path for path in target.iterdir() if path not in archives]
    if len(archives) != 1 or other:
        raise ValueError("Kaggle API must return exactly one fresh Dataset ZIP")
    archive_path = archives[0]
    extracted = target / "extracted"
    if extracted.exists() or extracted.is_symlink():
        raise FileExistsError("Refusing to reuse extracted checkpoint directory")
    extracted.mkdir()
    try:
        with zipfile.ZipFile(archive_path, "r") as archive:
            infos = archive.infolist()
            names = [info.filename for info in infos]
            if not infos or len(names) != len(set(names)) or any(info.is_dir() for info in infos):
                raise ValueError("Kaggle checkpoint ZIP has empty, duplicate or directory entries")
            total_size = 0
            for info in infos:
                name = info.filename
                rel = PurePosixPath(name)
                mode = (info.external_attr >> 16) & 0o170000
                if (not name or "\\" in name or rel.is_absolute() or len(rel.parts) != 1
                        or rel.parts[0] in {".", ".."} or rel.as_posix() != name
                        or mode == stat.S_IFLNK or info.flag_bits & 0x1):
                    raise ValueError("Kaggle checkpoint ZIP contains an unsafe member")
                total_size += info.file_size
                if total_size > 2 * 1024 * 1024 * 1024:
                    raise ValueError("Kaggle checkpoint ZIP exceeds the 2 GiB safety limit")
            bad = archive.testzip()
            if bad is not None:
                raise ValueError("Kaggle checkpoint ZIP CRC verification failed")
            for info in infos:
                destination = extracted / info.filename
                if destination.exists() or destination.is_symlink():
                    raise FileExistsError("Duplicate Kaggle checkpoint extraction target")
                with archive.open(info, "r") as source, destination.open("xb") as output:
                    while block := source.read(1024 * 1024):
                        output.write(block)
    except Exception:
        import shutil
        shutil.rmtree(extracted, ignore_errors=True)
        raise
    archive_path.unlink()
    files = []
    for base, directories, filenames in os.walk(extracted, followlinks=False):
        base = Path(base)
        for name in directories:
            if (base / name).is_symlink():
                raise ValueError("Symlink in Kaggle checkpoint read-back")
        for name in filenames:
            path = base / name
            if path.is_symlink() or not path.is_file():
                raise ValueError("Linked or non-file entry in Kaggle checkpoint read-back")
            files.append(path)
    if not files:
        raise ValueError("Kaggle API returned an empty checkpoint read-back")
    return extracted

def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def implementation_sha256():
    root = Path(__file__).parent
    h = hashlib.sha256()
    for name in ("sampling.py", "train.py"):
        raw = (root / name).read_bytes()
        h.update(name.encode("utf-8") + b"\0" + raw)
    return h.hexdigest()


def load_e2_config(path, expected_sha256):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("E2-A config missing or linked")
    actual = file_sha256(path)
    if actual != expected_sha256:
        raise ValueError("E2-A config SHA mismatch")
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema") == "e2a-weighted-sampling-v1":
        if config.get("training_config_overrides") != {} or config.get("replacement") is not True:
            raise ValueError("E2-A may only change replacement sampling")
        if config.get("num_samples_per_epoch") != 120000:
            raise ValueError("E2-A epoch draw count mismatch")
        if config.get("target_group_probabilities") != {"single": 0.4, "double_same": 0.2, "double_diff": 0.4}:
            raise ValueError("E2-A target mix mismatch")
    elif config.get("schema") == "e2-experiment-v1":
        validate_experiment_config(config)
    else:
        raise ValueError("Unsupported E2 experiment config schema")
    return config, actual


def validate_experiment_config(config):
    """Validate the locked, isolated E2-A/B/C/D/E ablation definitions."""
    experiment = config.get("experiment")
    if experiment not in {"E2-A", "E2-B", "E2-C", "E2-D", "E2-E"}:
        raise ValueError("Unknown E2 experiment")
    if config.get("num_samples_per_epoch") != 120000 or config.get("seed") != 42:
        raise ValueError("E2 must preserve the locked epoch length and seed")
    if config.get("base_e1_config_sha256") != "0bb7762ce5047aec1f9b027f00814c7e5f302131932713df8037eae422c3529a":
        raise ValueError("E2 base E1 config pin mismatch")
    if config.get("e1_manifest_sha256") != "a6c8ce5485ef4dcad1d1e8b78371425a539056c9ee490d0f4b540a809446aabb":
        raise ValueError("E2 E1 Manifest pin mismatch")
    if config.get("e0_dataset_lock_sha256") != "7e3fbe2557b1e571d9fbe1d150261d9c8c307d3cd32c7f86bae684793f748120":
        raise ValueError("E2 E0 lock pin mismatch")
    overrides = config.get("training_config_overrides")
    if not isinstance(overrides, dict):
        raise ValueError("E2 training overrides must be an object")
    allowed = {"lr", "scheduler", "epochs", "early_stopping_patience"}
    if set(overrides) - allowed:
        raise ValueError("E2 attempted an unsupported training override")
    expected = {
        "E2-A": {},
        "E2-B": {"lr": 0.0005, "scheduler": "plateau"},
        "E2-C": {"epochs": 30, "early_stopping_patience": 7},
        "E2-D": {},
        "E2-E": {"lr": 0.0005, "scheduler": "plateau", "epochs": 30, "early_stopping_patience": 7},
    }
    if overrides != expected[experiment]:
        raise ValueError("E2 override values do not match the approved experiment")
    if config.get("optimizer") != "Adam" or config.get("weight_decay") != 0.00001 or config.get("batch_size") != 8:
        raise ValueError("E2 changed locked optimizer, weight decay, or batch size")
    if config.get("sampling", {}).get("mode") not in {"e1_shuffle", "group_weighted", "overlap_weighted", "group_overlap_weighted"}:
        raise ValueError("Unsupported E2 sampling mode")
    if config["experiment"] in {"E2-A", "E2-E"} and config["sampling"]["mode"] not in {"group_weighted", "group_overlap_weighted"}:
        raise ValueError("E2-A/E require group sampling")
    if config["experiment"] == "E2-D" and config["sampling"]["mode"] != "overlap_weighted":
        raise ValueError("E2-D requires overlap-only sampling")
    if config["experiment"] in {"E2-B", "E2-C"} and config["sampling"]["mode"] != "e1_shuffle":
        raise ValueError("E2-B/C must preserve E1 sampling")
    mix = config.get("target_group_probabilities")
    if config["sampling"]["mode"] == "group_weighted":
        if mix != {"single": 0.4, "double_same": 0.2, "double_diff": 0.4}:
            raise ValueError("E2 group probabilities mismatch")
    if config["sampling"]["mode"] == "overlap_weighted":
        if mix != {"single": 10000 / 120000, "double_same": 20000 / 120000, "double_diff": 90000 / 120000}:
            raise ValueError("E2-D must preserve E1 group proportions")
    if config["sampling"]["mode"] == "group_overlap_weighted" and mix != {"single": 0.4, "double_same": 0.2, "double_diff": 0.4}:
        raise ValueError("E2-E group probabilities mismatch")
    if config["sampling"]["mode"] in {"overlap_weighted", "group_overlap_weighted"}:
        target = config.get("target_overlap_by_group")
        expected_overlap = {group: {"none": 0.2, "low": 0.2, "medium": 0.25, "high": 0.35}
                            for group in ("double_same", "double_diff")}
        if target != expected_overlap:
            raise ValueError("E2 overlap probabilities mismatch")
    if config.get("augmentation") != {"enabled": False}:
        raise ValueError("Unvalidated augmentation must remain disabled")
    if config.get("scheduler_options") != {"mode": "max", "factor": 0.5, "patience": 2, "min_lr": 0.00001}:
        raise ValueError("Scheduler contract must remain fixed")
    return config


def add_e2_sampling_metadata(base_config, e2_config, source_sha256):
    result = copy.deepcopy(base_config)
    if e2_config.get("schema") == "e2a-weighted-sampling-v1":
        experiment = {"experiment": "E2-A", "sampling": {"mode": "group_weighted"},
                      "target_group_probabilities": e2_config["target_group_probabilities"],
                      "target_overlap_by_group": None,
                      "num_samples_per_epoch": e2_config["num_samples_per_epoch"],
                      "sampler_seed_rule": e2_config["sampler_seed_rule"],
                      "training_config_overrides": {}, "scheduler_options": {"mode": "max", "factor": 0.5, "patience": 2, "min_lr": 0.00001},
                      "augmentation": {"enabled": False}}
    else:
        experiment = e2_config
    result.update(experiment.get("training_config_overrides", {}))
    result["experiment"] = f"{experiment['experiment']}-run"
    result["e2_experiment"] = {
        "schema": "e2-experiment-checkpoint-v1",
        "experiment": experiment["experiment"],
        "sampling": experiment["sampling"],
        "target_group_probabilities": experiment.get("target_group_probabilities"),
        "target_overlap_by_group": experiment.get("target_overlap_by_group"),
        "num_samples_per_epoch": experiment["num_samples_per_epoch"],
        "sampler_seed_rule": experiment.get("sampler_seed_rule", "none; use E1 shuffle order"),
        "training_config_overrides": experiment.get("training_config_overrides", {}),
        "scheduler_options": experiment["scheduler_options"],
        "augmentation": experiment["augmentation"],
        "source_sha256": source_sha256,
        "e2_config_sha256": experiment.get("_verified_sha256"),
    }
    return result


def effective_e2_config(base_config, e2_config, source_sha256, config_sha256):
    result = add_e2_sampling_metadata(base_config, e2_config, source_sha256)
    result["e2_experiment"]["e2_config_sha256"] = config_sha256
    return result


def effective_e2_config_sha256(base_config, e2_config, source_sha256, config_sha256):
    from experiments.e1.pipeline import canonical_json, digest
    return digest(canonical_json(effective_e2_config(
        base_config, e2_config, source_sha256, config_sha256)))


def build_weighted_loader(core, data, config, epoch=0, *, num_workers=None,
                          generator=None, persistent_workers=None, sampler_callback=None):
    """Build only a training loader; validation remains delegated to E1 loader."""
    e2 = config.get("e2_experiment")
    if not isinstance(e2, dict) and isinstance(config.get("e2a_sampling"), dict):
        legacy = config["e2a_sampling"]
        e2 = {**legacy, "sampling": {"mode": "group_weighted"},
              "target_group_probabilities": legacy.get("target_group_probabilities"),
              "target_overlap_by_group": None,
              "num_samples_per_epoch": legacy.get("num_samples_per_epoch")}
    if not isinstance(e2, dict):
        raise ValueError("Missing E2 experiment metadata in effective config")
    workers = core.default_loader_workers() if num_workers is None else num_workers
    if type(workers) is not int or workers < 0 or workers > 16:
        raise ValueError("Invalid DataLoader worker count")
    if persistent_workers is None:
        persistent_workers = workers > 0
    if type(persistent_workers) is not bool or (persistent_workers and workers == 0):
        raise ValueError("persistent_workers requires a positive worker count")
    sample_generator = generator if generator is not None else core.seed_epoch_sampler(
        torch.Generator(), config["model_seed"], epoch)
    if e2["sampling"]["mode"] == "group_weighted":
        mix = e2["target_group_probabilities"]
    elif e2["sampling"]["mode"] == "overlap_weighted":
        mix = e2["target_group_probabilities"]
    elif e2["sampling"]["mode"] == "group_overlap_weighted":
        mix = e2["target_group_probabilities"]
    else:
        raise ValueError("E1 shuffle must not use the E2 weighted sampler")
    sampler = make_sampler(data.rows, mix, e2["num_samples_per_epoch"], generator=sample_generator,
                           overlap_targets=e2.get("target_overlap_by_group"))
    worker_generator = torch.Generator().manual_seed(config["model_seed"] + epoch)
    options = {
        "batch_size": config["batch_size"],
        "sampler": sampler,
        "generator": worker_generator,
        "num_workers": workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": persistent_workers,
    }
    if workers:
        options["prefetch_factor"] = 2
        options["in_order"] = True
    loader = DataLoader(data, **options)
    if sampler_callback is not None:
        sampler_callback(sampler)
    return loader


def loader_for_phase(core, original_loader, data, config, epoch=0, shuffle=False, **kwargs):
    """Replace only E1's shuffled training loader; preserve its validation path."""
    if not shuffle:
        return original_loader(data, config, epoch=epoch, shuffle=False, **kwargs)
    e2 = config.get("e2_experiment")
    if not isinstance(e2, dict) and isinstance(config.get("e2a_sampling"), dict):
        e2 = {"sampling": {"mode": "group_weighted"}}
    if not isinstance(e2, dict) or e2["sampling"]["mode"] == "e1_shuffle":
        return original_loader(data, config, epoch=epoch, shuffle=True, **kwargs)
    return build_weighted_loader(core, data, config, epoch=epoch, **kwargs)


def _core_args(args):
    core = argparse.ArgumentParser(add_help=False)
    core.add_argument("--data", required=True, type=Path)
    core.add_argument("--e0-zip", required=True, type=Path)
    core.add_argument("--approval", required=True, type=Path)
    core.add_argument("--windows-acceptance-evidence", required=True, type=Path)
    core.add_argument("--output", type=Path)
    core.add_argument("--resume", type=Path)
    core.add_argument("--train", action="store_true")
    return core.parse_args(args)


def _verify_base_config(config, e2):
    from experiments.e1.pipeline import canonical_json, digest
    if digest(canonical_json(config)) != e2["base_e1_config_sha256"]:
        raise ValueError("Base E1 config identity mismatch")


def install_scheduler_min_lr(core, min_lr):
    """Temporarily pass the locked E2 scheduler floor into the unchanged E1 loop."""
    scheduler_module = core.torch.optim.lr_scheduler
    original = scheduler_module.ReduceLROnPlateau
    def configured(optimizer, *args, **kwargs):
        if "min_lr" in kwargs:
            raise ValueError("E2 scheduler min_lr must be controlled by its pinned config")
        return original(optimizer, *args, min_lr=min_lr, **kwargs)
    scheduler_module.ReduceLROnPlateau = configured
    def restore():
        scheduler_module.ReduceLROnPlateau = original
    return restore


def run_preflight(e2_config, args, output_path):
    """Run CPU-only accepted-input/config gates; GPU checks remain a separate stage."""
    from experiments.e1 import train as core
    cfg, report, rows, val_rows, provenance = core.load_windows_accepted_training_inputs(
        args.data, args.e0_zip, args.approval, args.windows_acceptance_evidence)
    _verify_base_config(cfg, e2_config)
    if report.get("manifest_sha256") != e2_config["e1_manifest_sha256"]:
        raise ValueError("E1 Manifest SHA differs from E2-A pin")
    effective_config_sha = effective_e2_config_sha256(
        cfg, e2_config, implementation_sha256(), e2_config["_verified_sha256"])
    summary = summarize_rows(rows)
    normalized = (e2_config if e2_config.get("schema") == "e2-experiment-v1" else {
        "experiment": "E2-A", "target_group_probabilities": e2_config["target_group_probabilities"],
        "num_samples_per_epoch": e2_config["num_samples_per_epoch"],
        "sampling": {"mode": "group_weighted"}, "target_overlap_by_group": None,
    })
    mode = normalized["sampling"]["mode"]
    if mode == "e1_shuffle":
        expected = {"sampling_mode": mode, "expected_group_draws": summary["group_counts"],
                    "expected_class_draws": summary["class_counts"],
                    "expected_overlap_draws": summary["overlap_counts"]}
    else:
        expected = expected_draw_distribution(rows, normalized["target_group_probabilities"],
                                              normalized["num_samples_per_epoch"],
                                              normalized.get("target_overlap_by_group"))
        expected["sampling_mode"] = mode
        expected["target_overlap_by_group"] = normalized.get("target_overlap_by_group")
    result = {
        "status": "PREFLIGHT_PASS_NO_TRAINING",
        "e2_config_sha256": e2_config["_verified_sha256"],
        "e2_source_sha256": implementation_sha256(),
        "effective_checkpoint_config_sha256": effective_config_sha,
        "e1_manifest_sha256": report["manifest_sha256"],
        "e1_config_sha256": e2_config["base_e1_config_sha256"],
        "e0_validation_count": len(val_rows),
        "data_provenance": provenance,
        "gpu": "NOT_CHECKED_IN_CPU_PREFLIGHT",
        "manifest_distribution": {k: summary[k] for k in ("row_count", "group_counts", "overlap_counts")},
        "expected_draw_distribution": expected,
        "training_started": False,
        "real_test_accessed": False,
    }
    path = Path(output_path)
    if path.exists() or path.is_symlink():
        raise FileExistsError("Preflight output already exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def _write_sampling_attempt(output, epoch, sampler, e2, source_sha):
    if sampler is None:
        return
    stats = sampler.last_draw_counts
    payload = {
        "schema": "e2-sampling-attempt-v1",
        "experiment": e2.get("experiment", "E2-A"),
        "epoch": epoch,
        "status": stats["status"] if stats else "NOT_OBSERVED",
        "draws": stats["drawn"] if stats else 0,
        "requested": e2["num_samples_per_epoch"],
        "group_counts": stats["group_counts"] if stats else {},
        "class_counts": stats["class_counts"] if stats else {},
        "overlap_counts": stats["overlap_counts"] if stats else {},
        "class_counts_by_group": stats.get("class_counts_by_group", {}) if stats else {},
        "overlap_counts_by_group": stats.get("overlap_counts_by_group", {}) if stats else {},
        "e2_config_sha256": e2["_verified_sha256"],
        "e2_source_sha256": source_sha,
        "written_unix_ns": time.time_ns(),
    }
    directory = Path(output) / "sampling_attempts"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"epoch-{epoch:02d}-attempt-{uuid.uuid4().hex}.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, target)


def main(argv=None):
    parser = argparse.ArgumentParser(description="E2-A E1-compatible weighted-sampling launcher")
    parser.add_argument("--e2-config", required=True, type=Path)
    parser.add_argument("--expected-e2-config-sha256", required=True)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--preflight-output", type=Path)
    parser.add_argument("--benchmark-only", action="store_true")
    known, rest = parser.parse_known_args(argv)
    e2, e2_sha = load_e2_config(known.e2_config, known.expected_e2_config_sha256)
    e2["_verified_sha256"] = e2_sha
    args = _core_args(rest)
    if known.preflight_only == known.benchmark_only:
        # Both false means a training run; both true is ambiguous.
        if known.preflight_only or known.benchmark_only:
            raise ValueError("Choose either --preflight-only or --benchmark-only")
    if known.preflight_only:
        if args.train or args.resume or args.output:
            raise ValueError("Preflight cannot train, resume, or create a training output")
        if known.preflight_output is None:
            raise ValueError("--preflight-output is required for preflight")
        run_preflight(e2, args, known.preflight_output)
        return 0
    if known.preflight_output is not None:
        raise ValueError("--preflight-output is only valid with preflight")
    if args.output is None:
        raise ValueError("Training/benchmark output path is required")
    if known.benchmark_only and (args.train or args.resume):
        raise ValueError("Benchmark-only cannot train or resume")
    if not known.benchmark_only and not args.train:
        raise ValueError("Training run requires --train; use --benchmark-only for the GPU probe")
    if args.resume and not args.train:
        raise ValueError("Resume requires --train")

    from experiments.e1 import train as core
    original_load = core.load_windows_accepted_training_inputs
    original_loader = core.loader
    original_report_progress = core.report_progress
    original_train_one_epoch = core.train_one_epoch
    original_evaluate = core.evaluate
    original_save_epoch_checkpoints = core.save_epoch_checkpoints
    source_sha = implementation_sha256()
    active = {"sampler": None, "train_seconds": None, "validation_seconds": None}

    def load_with_e2(*load_args, **load_kwargs):
        cfg, report, rows, val_rows, provenance = original_load(*load_args, **load_kwargs)
        _verify_base_config(cfg, e2)
        if report.get("manifest_sha256") != e2["e1_manifest_sha256"]:
            raise ValueError("E1 Manifest SHA differs from E2-A pin")
        effective = effective_e2_config(cfg, e2, source_sha, e2_sha)
        return effective, report, rows, val_rows, provenance

    def loader_with_e2(data, cfg, epoch=0, shuffle=False, **kwargs):
        if not shuffle:
            return loader_for_phase(core, original_loader, data, cfg, epoch=epoch,
                                    shuffle=False, **kwargs)
        experiment = cfg.get("e2_experiment", {})
        if experiment.get("sampling", {}).get("mode") == "e1_shuffle":
            return original_loader(data, cfg, epoch=epoch, shuffle=True, **kwargs)
        def remember(sampler):
            active["sampler"] = sampler
        return loader_for_phase(core, original_loader, data, cfg, epoch=epoch,
                                shuffle=True, sampler_callback=remember, **kwargs)

    def report_progress_with_e2(batches, phase, epoch, total_batches, **kwargs):
        try:
            yield from original_report_progress(batches, phase, epoch, total_batches, **kwargs)
        finally:
            if phase == "train":
                _write_sampling_attempt(args.output, epoch, active["sampler"], e2, source_sha)

    def measured_train(*train_args, **train_kwargs):
        started = time.perf_counter()
        try:
            return original_train_one_epoch(*train_args, **train_kwargs)
        finally:
            active["train_seconds"] = time.perf_counter() - started

    def measured_evaluate(*eval_args, **eval_kwargs):
        started = time.perf_counter()
        try:
            return original_evaluate(*eval_args, **eval_kwargs)
        finally:
            active["validation_seconds"] = time.perf_counter() - started

    def save_with_e2_metrics(checkpoint, *save_args, **save_kwargs):
        history = checkpoint.get("history")
        if not isinstance(history, list) or not history:
            raise ValueError("E2 checkpoint is missing completed-epoch history")
        optimizer_state = checkpoint.get("optimizer_state")
        groups = optimizer_state.get("param_groups") if isinstance(optimizer_state, dict) else None
        if not groups or not isinstance(groups[0].get("lr"), (int, float)):
            raise ValueError("E2 checkpoint is missing optimizer learning rate")
        record = history[-1]
        record["learning_rate"] = float(groups[0]["lr"])
        record["train_seconds"] = active["train_seconds"]
        record["validation_seconds"] = active["validation_seconds"]
        record["early_stopping_bad_epochs"] = checkpoint.get("e1_state", {}).get("bad_epochs")
        record["best_epoch_so_far"] = checkpoint.get("best_epoch")
        sampler = active.get("sampler")
        record["sampling_mode"] = (e2.get("sampling", {}).get("mode")
                                    if e2.get("schema") == "e2-experiment-v1" else "group_weighted")
        record["sampling_actual"] = sampler.last_draw_counts if sampler is not None else {
            "status": "E1_SHUFFLE_NO_REPLACEMENT", "drawn": 120000,
            "unique_rows": 120000, "repeat_draws": 0}
        return original_save_epoch_checkpoints(checkpoint, *save_args, **save_kwargs)

    core.load_windows_accepted_training_inputs = load_with_e2
    core.loader = loader_with_e2
    core.report_progress = report_progress_with_e2
    core.train_one_epoch = measured_train
    core.evaluate = measured_evaluate
    core.save_epoch_checkpoints = save_with_e2_metrics
    scheduler_restore = install_scheduler_min_lr(
        core, e2.get("scheduler_options", {}).get("min_lr", 0.00001))
    core_args = ["--data", str(args.data), "--e0-zip", str(args.e0_zip),
                 "--approval", str(args.approval),
                 "--windows-acceptance-evidence", str(args.windows_acceptance_evidence),
                 "--output", str(args.output)]
    if args.train:
        core_args.append("--train")
    if args.resume:
        core_args.extend(["--resume", str(args.resume)])
    old_argv = sys.argv
    try:
        sys.argv = [str(Path(core.__file__).resolve()), *core_args]
        core.main()
    finally:
        sys.argv = old_argv
        scheduler_restore()
        core.load_windows_accepted_training_inputs = original_load
        core.loader = original_loader
        core.report_progress = original_report_progress
        core.train_one_epoch = original_train_one_epoch
        core.evaluate = original_evaluate
        core.save_epoch_checkpoints = original_save_epoch_checkpoints
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
