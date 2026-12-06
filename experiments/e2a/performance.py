"""Compare the production batch loop on PNG and a verified ephemeral mmap on one T4."""

import argparse
import hashlib
import io
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np
from PIL import Image
import torch

from experiments.e1 import train as core
from experiments.e2a import train


MEASURED_BATCHES = 1000
WARMUP_BATCHES = 50
TARGET_SECONDS = 600


class VerifiedMmap:
    """Run-local cache, indexed by the already verified Manifest order."""
    def __init__(self, original, directory):
        self.rows = original.rows
        self.path = Path(directory) / "images.uint8"
        size = len(self.rows) * 36 * 36
        if shutil.disk_usage(directory).free < size + 256 * 1024**2:
            raise OSError("Insufficient working disk for verified image mmap")
        with self.path.open("xb") as stream:
            for row in self.rows:
                raw = (original.root / row["image_path"]).read_bytes()
                if hashlib.sha256(raw).hexdigest() != row["png_sha256"]:
                    raise ValueError(f"PNG checksum mismatch: {row['sample_id']}")
                with Image.open(io.BytesIO(raw)) as image:
                    if image.format != "PNG" or image.mode != "L" or image.size != (36, 36):
                        raise ValueError("Invalid verified PNG contract")
                    stream.write(image.tobytes())
        if self.path.stat().st_size != size:
            raise ValueError("Image mmap size differs from Manifest")
        self._mapping = None
        self._pid = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if self._pid != os.getpid():
            self._mapping = np.memmap(self.path, mode="r", dtype=np.uint8,
                                      shape=(len(self.rows), 36, 36))
            self._pid = os.getpid()
        pixels = self._mapping[index].astype(np.float32) / 255
        return torch.from_numpy(pixels[None]), self.rows[index]["class_id"]

    def __getstate__(self):
        return {**vars(self), "_mapping": None, "_pid": None}

    def close(self):
        self._mapping = None
        self._pid = None


def performance_gate(report, config_sha, device, packed_sha=None):
    if (not isinstance(report, dict) or report.get("config_sha256") != config_sha
            or report.get("device") != device or "T4" not in device.upper()
            or report.get("measured_batches", 0) < MEASURED_BATCHES
            or report.get("train_draws") != 120000 or report.get("batch_size") != 8
            or report.get("validation_rows") != 3250
            or report.get("precision") != "float32"):
        raise ValueError("Missing or incompatible T4 comparison benchmark")
    cases = report["cases"]
    if packed_sha is not None:
        if report.get("packed_manifest_sha256") != packed_sha or set(cases) != {"packed"}:
            raise ValueError("Benchmark does not match the pinned packed dataset")
    elif set(cases) != {"png", "mmap"}:
        raise ValueError("Both input pipelines must be measured")
    for case in cases.values():
        for key in ("epoch_seconds", "cache_seconds", "checkpoint_seconds"):
            if type(case[key]) not in (int, float) or not math.isfinite(case[key]) or case[key] < 0:
                raise ValueError("Invalid performance timing")
        case["first_epoch_seconds"] = case["epoch_seconds"] + case["cache_seconds"] + case["checkpoint_seconds"]
    choice = min(cases, key=lambda name: cases[name]["first_epoch_seconds"])
    if cases[choice]["first_epoch_seconds"] > TARGET_SECONDS:
        raise ValueError(f"T4 performance gate BLOCKED: best {choice} = "
                         f"{cases[choice]['first_epoch_seconds']:.1f}s incl. setup and checkpoint; target <=600s")
    return choice


def compare(args):
    device = core.cuda_preflight()["device"]
    cfg_variant, variant_sha = train.load_e2_config(args.e2_config, args.expected_e2_config_sha256)
    if args.packed_sha:
        from experiments.e2a.packed import load
        print("Reading and verifying packed arrays in RAM", flush=True)
        started = time.perf_counter()
        cfg, meta, original, val = load(args.data, args.packed_sha, args.approval,
                                       args.windows_acceptance_evidence)
        packed_setup_seconds = time.perf_counter() - started
        rows, validation = original.rows, val.rows
        report = {"manifest_sha256": meta["train_manifest_sha256"]}
    else:
        cfg, report, rows, validation, _ = core.load_windows_accepted_training_inputs(
            args.data, args.e0_zip, args.approval, args.windows_acceptance_evidence)
        original = core.PngData(rows, root=args.data)
        val = core.e0_validation_data(validation, args.e0_zip)
    train._verify_base_config(cfg, cfg_variant)
    if report["manifest_sha256"] != cfg_variant["e1_manifest_sha256"]:
        raise ValueError("E1 Manifest differs from experiment pin")
    cfg = train.effective_e2_config(cfg, cfg_variant, train.implementation_sha256(), variant_sha)
    cfg_sha = core.digest(core.canonical_json(cfg))
    args.output.mkdir(parents=True, exist_ok=False)
    from experiments.e2a.diagnostics import Evidence
    evidence = Evidence(args.output, args.evidence_dataset)
    evidence.emit("benchmark_started", device=device, torch=torch.__version__, cuda=torch.version.cuda,
                  manifest_sha256=report["manifest_sha256"], config_sha256=cfg_sha)

    def measure(dataset, name):
        core.seed_all(cfg["model_seed"])
        model = core.CapsNet().to("cuda:0")
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        loss = core.MarginLoss()
        generator = core.seed_epoch_sampler(torch.Generator(), cfg["model_seed"], 1)
        loader = train.loader_for_phase(core, core.loader, dataset, cfg, epoch=1, shuffle=True,
                                       generator=generator)
        batches = iter(loader)
        core.train_one_epoch(model, itertools.islice(batches, WARMUP_BATCHES), optimizer,
                             loss, "cuda:0", core.capsule_lengths)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        input_wait = 0.0
        sample_order = hashlib.sha256()

        def timed_batches():
            nonlocal input_wait
            for index in range(MEASURED_BATCHES):
                started = time.perf_counter()
                images, labels = next(batches)
                input_wait += time.perf_counter() - started
                sample_order.update(images.numpy().tobytes())
                sample_order.update(labels.numpy().tobytes())
                yield images, labels
                if (index + 1) % 100 == 0:
                    print(f"{name} benchmark {index+1}/{MEASURED_BATCHES}", flush=True)

        telemetry_path = args.output / f"{name}-gpu.csv"
        with telemetry_path.open("x", encoding="utf-8") as telemetry_file:
            executable = shutil.which("nvidia-smi")
            telemetry = subprocess.Popen(
                [executable, "--id=0", "--query-gpu=timestamp,utilization.gpu,memory.used",
                 "--format=csv", "--loop=1"], stdout=telemetry_file, stderr=subprocess.DEVNULL
            ) if executable else None
            started = time.perf_counter()
            cpu_started = time.process_time()
            try:
                metrics = core.train_one_epoch(model, timed_batches(), optimizer, loss, "cuda:0", core.capsule_lengths)
                torch.cuda.synchronize()
                seconds = time.perf_counter() - started
                main_cpu_seconds = time.process_time() - cpu_started
            finally:
                if telemetry is not None and telemetry.poll() is None:
                    telemetry.terminate()
                    try:
                        telemetry.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        telemetry.kill()
                        telemetry.wait()
        if metrics["sample_count"] != MEASURED_BATCHES * cfg["batch_size"]:
            raise ValueError("Incorrect number of benchmark draws")
        # Capture device transfers, routing, backward and optimizer operators
        # outside the window used to forecast throughput.
        profile_path = args.output / f"{name}-operators.json"
        profile_error = None
        import torch.profiler as profiler
        try:
            with profiler.profile(activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.CUDA]) as trace:
                core.train_one_epoch(model, itertools.islice(batches, 5), optimizer,
                                     loss, "cuda:0", core.capsule_lengths)
            trace.export_chrome_trace(str(profile_path))
        except (RuntimeError, OSError) as exc:
            profile_error = type(exc).__name__
        del batches, loader
        started = time.perf_counter()
        core.evaluate(model, val, cfg, "cuda:0")
        torch.cuda.synchronize()
        validation_seconds = time.perf_counter() - started
        with tempfile.TemporaryDirectory(dir=args.output) as temporary:
            checkpoint_dir = Path(temporary)
            checkpoint = {"model": model.state_dict(), "optimizer": optimizer.state_dict()}
            started = time.perf_counter()
            for name in ("best.pt", "last.pt"):
                path = checkpoint_dir / name
                torch.save(checkpoint, path)
                train.file_sha256(path)
            local_checkpoint = time.perf_counter() - started
        return dict(measured_train_seconds=seconds, input_wait_seconds=input_wait, main_cpu_seconds=main_cpu_seconds,
                    validation_seconds=validation_seconds,
                    epoch_seconds=seconds / MEASURED_BATCHES * len(rows)/cfg["batch_size"] + validation_seconds,
                    local_checkpoint_seconds=local_checkpoint, batch_order_sha256=sample_order.hexdigest(),
                    peak_vram_allocated=torch.cuda.max_memory_allocated(),
                    peak_vram_reserved=torch.cuda.max_memory_reserved(), metrics=metrics,
                    gpu_telemetry=telemetry_path.name if telemetry_path.stat().st_size else None,
                    operator_trace=profile_path.name if profile_error is None else None,
                    operator_trace_error=profile_error)

    if args.packed_sha:
        packed = measure(original, "packed")
        packed["cache_seconds"] = packed_setup_seconds
        packed["checkpoint_seconds"] = packed["local_checkpoint_seconds"] + args.remote_checkpoint_seconds
        result = dict(config_sha256=cfg_sha, device=device, precision="float32", measured_batches=MEASURED_BATCHES,
                      warmup_batches=WARMUP_BATCHES, train_draws=len(rows), batch_size=cfg["batch_size"],
                      validation_rows=len(validation), manifest_sha256=report["manifest_sha256"],
                      packed_manifest_sha256=args.packed_sha,
                      remote_checkpoint_seconds=args.remote_checkpoint_seconds,
                      remote_checkpoint_basis="conservative reserve; full upload/read-back not timed by benchmark",
                      cases={"packed": packed})
        (args.output / "benchmark.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        evidence.emit("benchmark_report", report=result)
        return
    print("Comparing original PNG pipeline on T4", flush=True)
    png = measure(original, "png")
    png["cache_seconds"] = 0.0
    evidence.emit("png_complete", **png)
    torch.cuda.empty_cache()
    with tempfile.TemporaryDirectory(dir=args.output) as temporary:
        started = time.perf_counter()
        cached = VerifiedMmap(original, temporary)
        cache_seconds = time.perf_counter() - started
        evidence.emit("mmap_cache_built", seconds=cache_seconds, rows=len(cached))
        print("Comparing verified mmap pipeline on the same T4", flush=True)
        try:
            mmap = measure(cached, "mmap")
        finally:
            cached.close()
        mmap["cache_seconds"] = cache_seconds
    evidence.emit("mmap_complete", **mmap)
    if png["batch_order_sha256"] != mmap["batch_order_sha256"] or png["metrics"] != mmap["metrics"]:
        raise ValueError("T4 comparison changed input tensors, sampler order or training metrics")
    for case in (png, mmap):
        case["checkpoint_seconds"] = case["local_checkpoint_seconds"] + args.remote_checkpoint_seconds
    result = dict(config_sha256=cfg_sha, device=device, precision="float32", measured_batches=MEASURED_BATCHES,
                  warmup_batches=WARMUP_BATCHES, train_draws=len(rows), batch_size=cfg["batch_size"],
                  validation_rows=len(validation), manifest_sha256=report["manifest_sha256"],
                  remote_checkpoint_seconds=args.remote_checkpoint_seconds,
                  remote_checkpoint_basis="reserve derived from sink probe/readback; full publish timing unverified",
                  cases={"png": png, "mmap": mmap})
    (args.output / "benchmark.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    evidence.emit("benchmark_report", report=result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-only", action="store_true", required=True)
    parser.add_argument("--e2-config", type=Path, required=True)
    parser.add_argument("--expected-e2-config-sha256", required=True)
    for name in ("data", "e0-zip", "approval", "windows-acceptance-evidence", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--remote-checkpoint-seconds", type=float, required=True)
    parser.add_argument("--evidence-dataset")
    parser.add_argument("--packed-sha")
    args = parser.parse_args()
    if not math.isfinite(args.remote_checkpoint_seconds) or args.remote_checkpoint_seconds < 120:
        parser.error("Checkpoint reserve must be at least 120 seconds")
    compare(args)


if __name__ == "__main__":
    main()
