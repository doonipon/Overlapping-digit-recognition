"""Short T4 diagnostic on the official input and training loop."""

import argparse
import io
import itertools
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import time
import uuid

import torch
from PIL import Image

from experiments.e1 import train as core
from experiments.e1.kaggle_training import _sink_state
from experiments.e2a import train
from experiments.e2a.checkpoint_orchestration import kaggle_sink_state_info, safe_exception_summary


class Evidence:
    """Append each completed stage locally and optionally verify a remote copy."""

    def __init__(self, output, handle=None):
        output.mkdir(parents=True, exist_ok=True)
        self.path = output / f"e2-diagnostic-{uuid.uuid4().hex}.jsonl"
        self.handle = handle
        self.previous_sha = None
        if handle:
            from kaggle.api.kaggle_api_extended import KaggleApi
            import kagglehub

            owner, separator, slug = handle.partition("/")
            if not (owner == "phngngbchminh" and separator and slug.startswith("e2-profile-")):
                raise ValueError("Use a dedicated private phngngbchminh/e2-profile-* evidence dataset")
            self.api = KaggleApi()
            self.api.authenticate()
            self.upload = kagglehub.dataset_upload

    def emit(self, stage, **payload):
        row = {"stage": stage, "unix_seconds": time.time(), **payload}
        line = json.dumps(row, ensure_ascii=False)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        print(line, flush=True)
        if self.handle:
            try:
                self._persist()
            except Exception as exc:
                detail = safe_exception_summary(exc)
                raise RuntimeError(f"Evidence persistence failed: {detail}; local log: {self.path}") from None

    def _persist(self):
        with tempfile.TemporaryDirectory(dir=self.path.parent) as temporary:
            root = Path(temporary)

            def state():
                return _sink_state(kaggle_sink_state_info(self.api, self.handle, root / "metadata"))

            def verify(folder, expected):
                payload = folder / self.path.name
                auxiliary = {"README.md", "README.txt", "dataset-metadata.json"}
                if expected is not None:
                    auxiliary.add(self.path.name)
                if any(p.name not in auxiliary for p in folder.iterdir()):
                    raise ValueError("Evidence dataset already contains data from another run")
                return expected is None or (payload.is_file() and train.file_sha256(payload) == expected)

            if state() not in {"READY", "COMPLETE", "COMPLETED", "SUCCESS"}:
                raise RuntimeError("Evidence dataset is not ready")
            before = train.fresh_kaggle_api_download(self.api, self.handle, root / "before")
            if not verify(before, self.previous_sha):
                raise ValueError("Previous evidence version differs")
            package = root / "upload"
            package.mkdir()
            shutil.copyfile(self.path, package / self.path.name)
            expected = train.file_sha256(package / self.path.name)
            self.upload(self.handle, str(package), version_notes="Incremental E2 profiling evidence")
            last_error = "not ready"
            for attempt in range(6):
                try:
                    if state() in {"READY", "COMPLETE", "COMPLETED", "SUCCESS"}:
                        after = train.fresh_kaggle_api_download(self.api, self.handle, root / f"after-{attempt}")
                        if verify(after, expected):
                            self.previous_sha = expected
                            print(f"Evidence read-back PASS {self.handle} {expected}", flush=True)
                            return
                        last_error = "stale payload"
                except Exception as exc:
                    last_error = safe_exception_summary(exc)
                if attempt < 5:
                    time.sleep(min(2 ** attempt, 10))
            raise RuntimeError(f"Evidence was not verified after upload: {last_error}")


def run(args, evidence):
    started = time.monotonic()
    device = core.cuda_preflight()
    variant, variant_sha = train.load_e2_config(args.e2_config, args.expected_e2_config_sha256)
    base, report, rows, validation, _ = core.load_windows_accepted_training_inputs(
        args.data, args.e0_zip, args.approval, args.windows_acceptance_evidence)
    train._verify_base_config(base, variant)
    if report["manifest_sha256"] != variant["e1_manifest_sha256"]:
        raise ValueError("Diagnostic Manifest differs from experiment pin")
    cfg = train.effective_e2_config(base, variant, train.implementation_sha256(), variant_sha)
    data = core.PngData(rows, root=args.data)
    loss = core.MarginLoss()
    command = shutil.which("nvidia-smi")
    driver = subprocess.run([command, "--query-gpu=name,driver_version,clocks.sm,memory.total",
                             "--format=csv"], capture_output=True, text=True,
                            timeout=5, check=False).stdout.strip() if command else None
    evidence.emit("environment", **device, torch=torch.__version__, cuda=torch.version.cuda,
                  platform=platform.platform(), cpu_count=os.cpu_count(), workers=core.default_loader_workers(),
                  affinity=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                  data_root=str(args.data), pin_memory=True, prefetch_factor=2, driver=driver,
                  manifest_sha256=report["manifest_sha256"], config_sha256=variant_sha,
                  seconds=time.monotonic()-started)

    def measure(name, config, factory):
        core.seed_all(config["model_seed"])
        model = core.CapsNet().to("cuda:0")
        optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
        begin = time.monotonic()
        seed = core.seed_epoch_sampler(torch.Generator(), config["model_seed"], 1)
        loader = factory(data, config, epoch=1, shuffle=True, generator=seed)
        iterator = iter(loader)
        core.train_one_epoch(model, itertools.islice(iterator, 8), optimizer, loss, "cuda:0", core.capsule_lengths)
        torch.cuda.synchronize()
        setup_seconds = time.monotonic() - begin
        # Keep the timed path identical to production, with no per-step CUDA
        # synchronization beyond the checks already present in the engine.
        def batches():
            for index in range(40):
                t0 = time.monotonic()
                batch = next(iterator)
                wait.append(time.monotonic()-t0)
                selected.append(batch)
                yield batch
                if (index+1)%10 == 0:
                    print(f"{name} {index+1}/40", flush=True)
        selected, wait = [], []
        torch.cuda.reset_peak_memory_stats()
        t0 = time.monotonic()
        metrics = core.train_one_epoch(model, batches(), optimizer, loss, "cuda:0", core.capsule_lengths)
        torch.cuda.synchronize()
        elapsed = time.monotonic()-t0
        evidence.emit(name, measured_batches=40, warmup_batches=8, seconds=elapsed,
                      loader_wait_seconds=sum(wait), setup_seconds=setup_seconds,
                      peak_vram_allocated=torch.cuda.max_memory_allocated(), **metrics)
        return selected

    measure("e1_shuffle_production_loop", base, core.loader)
    selected = measure("e2_sampler_production_loop", cfg,
                       lambda *a, **kw: train.loader_for_phase(core, core.loader, *a, **kw))
    # Separate PNG service costs on real rows outside the throughput window.
    from hashlib import sha256

    png_phases = {"read_seconds": 0.0, "sha256_seconds": 0.0, "decode_seconds": 0.0}
    for row in rows[::max(1, len(rows)//128)][:128]:
        start = time.monotonic()
        raw = (args.data / row["image_path"]).read_bytes()
        read_done = time.monotonic()
        if sha256(raw).hexdigest() != row["png_sha256"]:
            raise ValueError("Training PNG changed during service-time probe")
        hash_done = time.monotonic()
        with Image.open(io.BytesIO(raw)) as image:
            if image.format != "PNG" or image.mode != "L" or image.size != (36, 36):
                raise ValueError("Invalid PNG in service-time probe")
            image.load()
        png_phases["read_seconds"] += read_done - start
        png_phases["sha256_seconds"] += hash_done - read_done
        png_phases["decode_seconds"] += time.monotonic() - hash_done
    evidence.emit("png_service_time", images=min(128, len(rows)), **png_phases)
    # Run stage probes on the same real batches, outside the throughput window.
    model = core.CapsNet().to("cuda:0")
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    phases = {name: 0.0 for name in ("copy", "forward_and_loss", "backward", "optimizer")}

    def timed(name, function):
        torch.cuda.synchronize()
        t0 = time.monotonic()
        value = function()
        torch.cuda.synchronize()
        phases[name] += time.monotonic() - t0
        return value

    for x, y in selected[:8]:
        optimizer.zero_grad(set_to_none=True)
        x, y = timed("copy", lambda: (x.to("cuda:0"), y.to("cuda:0")))
        value = timed("forward_and_loss", lambda: loss(core.capsule_lengths(model(x)), y))
        timed("backward", value.backward)
        timed("optimizer", optimizer.step)
    evidence.emit("synchronized_component_probe", batches=8, **phases)
    val = core.e0_validation_data(validation, args.e0_zip)
    t0 = time.monotonic()
    with torch.inference_mode():
        model.eval()
        for images, _ in itertools.islice(core.loader(val, cfg, shuffle=False), 24):
            model(images.to("cuda:0"))
        torch.cuda.synchronize()
    evidence.emit("validation_subset", batches=24, seconds=time.monotonic()-t0,
                  sha_scope="locked E0 reader", full_validation=False)
    evidence.emit("complete", acceptance="DIAGNOSTIC_ONLY", official_training=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "e0-zip", "approval", "windows-acceptance-evidence", "output", "e2-config"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--expected-e2-config-sha256", required=True)
    parser.add_argument("--evidence-dataset")
    args = parser.parse_args()
    try:
        evidence = Evidence(args.output, args.evidence_dataset)
        evidence.emit("diagnostic_started", official_training=False, acceptance="DIAGNOSTIC_ONLY")
        run(args, evidence)
    except Exception as exc:
        raise SystemExit(str(safe_exception_summary(exc))) from None


if __name__ == "__main__":
    main()
