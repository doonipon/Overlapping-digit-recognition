"""Bound a Kaggle training session without changing checkpoint identity."""

import argparse
import json
import math
from pathlib import Path
import tempfile
import time


class SessionBudget:
    def __init__(self, ack, initial_epoch, epoch_seconds, checkpoint_seconds, deadline,
                 *, clock=time.time, sleep=time.sleep):
        if any(not math.isfinite(n) or n < 0 for n in (epoch_seconds, checkpoint_seconds, deadline)):
            raise ValueError("Invalid session timing")
        if epoch_seconds == 0 or initial_epoch < 0:
            raise ValueError("Invalid initial epoch or benchmark duration")
        self.ack = ack
        self.last_durable = initial_epoch
        self.epoch_seconds = epoch_seconds
        self.checkpoint_seconds = checkpoint_seconds
        self.deadline = deadline
        self.clock = clock
        self.sleep = sleep
        self.epoch_started = None

    @property
    def reserve(self):
        return max(120.0, self.checkpoint_seconds * 1.5)

    def start_epoch(self, epoch):
        if self.epoch_started is not None:
            self.epoch_seconds = max(self.epoch_seconds, self.clock() - self.epoch_started)
        expected = epoch - 1
        while self.last_durable < expected:
            if self.clock() >= self.deadline - self.reserve:
                raise TimeoutError("Insufficient time while waiting for previous checkpoint read-back")
            try:
                receipt = json.loads(self.ack.read_text(encoding="utf-8"))
            except FileNotFoundError:
                receipt = None
            if receipt is not None:
                durable = receipt["epoch"]
                sync = receipt["sync_seconds"]
                if type(durable) is not int or not self.last_durable <= durable <= expected:
                    raise ValueError("Unexpected durable checkpoint epoch")
                if type(sync) not in (int, float) or not math.isfinite(sync) or sync < 0:
                    raise ValueError("Invalid checkpoint read-back timing")
                self.last_durable = durable
                self.checkpoint_seconds = max(self.checkpoint_seconds, sync)
            if self.last_durable < expected:
                self.sleep(1)
        remaining = self.deadline - self.clock()
        required = self.epoch_seconds * 1.25 + self.reserve
        if remaining <= required:
            print(f"E2_BUDGET_STOP epoch={epoch} remaining={remaining:.1f}s required={required:.1f}s", flush=True)
            raise TimeoutError("Insufficient session budget before next epoch")
        self.epoch_started = self.clock()
        print(f"E2_EPOCH_ADMITTED epoch={epoch} remaining={remaining:.1f}s reserve={self.reserve:.1f}s", flush=True)


def main(argv=None):
    from experiments.e1 import train as core
    from experiments.e2a import train
    from experiments.e2a.performance import VerifiedMmap

    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--ack", type=Path, required=True)
    parser.add_argument("--initial-epoch", type=int, required=True)
    parser.add_argument("--epoch-seconds", type=float, required=True)
    parser.add_argument("--checkpoint-seconds", type=float, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    parser.add_argument("--input-mode", choices=("png", "mmap", "packed"), required=True)
    parser.add_argument("--packed-sha")
    parser.add_argument("--e2-config", type=Path, required=True)
    parser.add_argument("--expected-e2-config-sha256", required=True)
    args, rest = parser.parse_known_args(argv)
    e2_args = ["--e2-config", str(args.e2_config),
               "--expected-e2-config-sha256", args.expected_e2_config_sha256, *rest]
    if args.ack.exists() or args.ack.is_symlink():
        raise FileExistsError("Checkpoint acknowledgement path must be fresh")
    budget = SessionBudget(args.ack, args.initial_epoch, args.epoch_seconds,
                           args.checkpoint_seconds, args.deadline)
    original_progress = core.report_progress
    original_budget = core.within_budget
    original_data = core.PngData
    original_val_data = core.e0_validation_data
    original_inputs = core.load_windows_accepted_training_inputs
    original_load_checkpoint = core.load_checkpoint
    inputs = train._core_args(rest)
    train_root = inputs.data.resolve()
    caches = []

    def checked_resume(path, **kwargs):
        from experiments.e2a.resume_validation import validate_resume_state
        restored = original_load_checkpoint(path, **kwargs)
        expected_config = kwargs["expected_metadata"]["config"]
        config_sha = core.digest(core.canonical_json(expected_config))
        source_sha = core.digest(b"".join(
            item.read_bytes() for item in sorted(Path(core.__file__).parent.glob("*.py"))
        ))
        status = validate_resume_state(restored, expected_epoch=args.initial_epoch,
                                       source_sha=source_sha, config_sha=config_sha)
        best = core.torch.load(Path(path).with_name("best.pt"), map_location="cpu", weights_only=True)
        if any(best.get(key) != value for key, value in kwargs["expected_metadata"].items()):
            raise ValueError("Best checkpoint metadata differs from the current run")
        validate_resume_state(best, expected_epoch=status["best_epoch"],
                              source_sha=source_sha, config_sha=config_sha)
        print("E2_RESUME_STATE_VERIFIED " + json.dumps(status, sort_keys=True), flush=True)
        return restored

    def progress(batches, phase, epoch, total_batches, **kwargs):
        if phase == "train":
            budget.start_epoch(epoch)
        yield from original_progress(batches, phase, epoch, total_batches, **kwargs)

    def within_budget(batches, deadline):
        cutoff = time.perf_counter() + max(0, budget.deadline - budget.clock() - budget.reserve)
        yield from original_budget(batches, min(cutoff, deadline))

    core.report_progress = progress
    core.within_budget = within_budget
    if inputs.resume:
        core.load_checkpoint = checked_resume
    try:
        if args.input_mode == "packed":
            from experiments.e2a.packed import accepted_inputs, load
            if not args.packed_sha:
                raise ValueError("Packed manifest SHA is required")
            started = time.perf_counter()
            cfg, meta, packed_train, packed_val = load(
                inputs.data, args.packed_sha, inputs.approval, inputs.windows_acceptance_evidence)
            print(f"E2_PACKED_READY seconds={time.perf_counter()-started:.1f}", flush=True)
            core.load_windows_accepted_training_inputs = lambda *_: accepted_inputs(
                cfg, meta, packed_train, packed_val, args.packed_sha)
            core.PngData = lambda rows, **kwargs: packed_train if rows is packed_train.rows else (
                packed_val if rows is packed_val.rows else original_data(rows, **kwargs))
            core.e0_validation_data = lambda rows, source: packed_val
            return train.main(e2_args)
        if args.input_mode == "png":
            return train.main(e2_args)
        with tempfile.TemporaryDirectory(prefix="e2-verified-cache-", dir=args.ack.parent) as directory:
            def dataset(rows, root=None, zip_path=None):
                original = original_data(rows, root=root, zip_path=zip_path)
                if root is None or Path(root).resolve() != train_root or zip_path is not None:
                    return original
                started = time.perf_counter()
                cache = VerifiedMmap(original, directory)
                caches.append(cache)
                print(f"E2_CACHE_READY rows={len(cache)} seconds={time.perf_counter()-started:.1f}", flush=True)
                return cache

            core.PngData = dataset
            try:
                return train.main(e2_args)
            finally:
                for cache in caches:
                    cache.close()
    finally:
        core.report_progress = original_progress
        core.within_budget = original_budget
        core.PngData = original_data
        core.e0_validation_data = original_val_data
        core.load_windows_accepted_training_inputs = original_inputs
        core.load_checkpoint = original_load_checkpoint


if __name__ == "__main__":
    raise SystemExit(main())
