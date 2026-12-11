"""CPU-only comparison on accepted E1 PNGs. No model or checkpoint is opened."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from experiments.e1 import train as core
from experiments.e2a.sampling import make_sampler
from experiments.e2a.train import file_sha256, load_e2_config


def profile(root, config_path, config_sha, count):
    config, _ = load_e2_config(config_path, config_sha)
    rows = core._read_accepted_e1_manifest(root / "manifest.jsonl", config["e1_manifest_sha256"])
    print(f"Verified {len(rows)} Manifest rows", flush=True)
    seed = core.seed_epoch_sampler(torch.Generator(), 42, 1)
    started = time.perf_counter()
    sampler = make_sampler(rows, config["target_group_probabilities"], config["num_samples_per_epoch"],
                           generator=seed, overlap_targets=config.get("target_overlap_by_group"))
    order = list(iter(sampler))[:count + 160]
    sampler_seconds = time.perf_counter() - started
    shuffled = torch.randperm(len(rows), generator=core.seed_epoch_sampler(torch.Generator(), 42, 1))
    data = core.PngData(rows, root=root)
    result = {"manifest_sha256": config["e1_manifest_sha256"], "count": count,
              "warmup_draws": 160, "sampler_build_and_full_draw_seconds": sampler_seconds,
              "torch": torch.__version__, "accelerator": "CPU", "root": str(root)}

    def measure(indices):
        for i in indices[:160]:
            data[i]
        started = time.perf_counter()
        for i in indices[160:]:
            data[i]
        return time.perf_counter() - started

    result["shuffle_png_seconds"] = measure(shuffled[:count + 160].tolist())
    result["weighted_png_seconds"] = measure(order)
    timings = dict(read=0.0, sha256=0.0, decode=0.0)
    cache = {}
    started = time.perf_counter()
    for index in dict.fromkeys(order):
        row = rows[index]
        t0 = time.perf_counter()
        raw = (root / row["image_path"]).read_bytes()
        t1 = time.perf_counter()
        if hashlib.sha256(raw).hexdigest() != row["png_sha256"]:
            raise ValueError(f"PNG checksum mismatch: {row['sample_id']}")
        t2 = time.perf_counter()
        with Image.open(io.BytesIO(raw)) as image:
            if image.mode != "L" or image.size != (36, 36):
                raise ValueError("Invalid PNG tensor contract")
            pixels = np.array(image, dtype=np.uint8)
        timings["read"] += t1 - t0
        timings["sha256"] += t2 - t1
        timings["decode"] += time.perf_counter() - t2
        cache[index] = (pixels, row["class_id"])
    result["subset_cache_build_seconds"] = time.perf_counter() - started
    result["subset_cache_unique_rows"] = len(cache)
    result["subset_cache_raw_bytes"] = len(cache) * 36 * 36
    result["subset_cache_components_seconds"] = timings

    def cached(index):
        pixels, label = cache[index]
        return torch.from_numpy((pixels.astype(np.float32) / 255)[None]), label

    for index in order:
        original, label = data[index]
        tensor, cached_label = cached(index)
        if label != cached_label or not torch.equal(original, tensor):
            raise ValueError("Cache changed a label or tensor")
    started = time.perf_counter()
    for index in order[160:]:
        cached(index)
    result["subset_cache_lookup_seconds"] = time.perf_counter() - started
    result["tensor_and_label_equality"] = "PASS"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--config-sha", required=True)
    parser.add_argument("--count", type=int, default=2000)
    args = parser.parse_args()
    if not 0 < args.count <= 10000:
        parser.error("count must be in [1, 10000]")
    if file_sha256(args.config) != args.config_sha:
        raise SystemExit("Config pin mismatch")
    print(json.dumps(profile(args.data, args.config, args.config_sha, args.count), indent=2))


if __name__ == "__main__":
    main()
