# E1 T4: CPU preparation first, GPU benchmark second

## Scope and defaults

MODE='pilot' and DATA_BENCHMARK=False remain defaults. No 120k generation, epoch training, checkpoint selection or automatic Human QA approval. Config, generator, split, E0 and training runner are unchanged. Kaggle/GPU results are NOT RUN until actual evidence is returned.

## Why inputs no longer repack

The old input stage scanned/hashed 39,007 files, wrote a new ZIP containing 39,000 PNGs, then scanned/hashed it again in later processes. Raw IDX was also recompressed. This is removed, not hidden behind a larger timeout.

E0Reader accepts the original pinned ZIP or an extracted directory. It checks the exact complete file set, the independently pinned dataset_lock SHA and every payload SHA. Four bounded worker threads, batches of 256, progress at least each completed batch after two seconds. No test PNG decode or test JSON parse: test bytes are opaque integrity hashes only. The CPU pipeline combines train/val PNG hash and geometry audit in the same read. The verified reader is borrowed by pilot generation in the same process, avoiding a second full 39k pass. Individual subsequent reads still verify their bytes; no cross-process verification cache is accepted.

MNIST can be separate raw IDX files or original gzip. Both are checked against pinned raw SHA; original gzip MD5 also checked during preparation. The only output is a small path descriptor JSON. The loader rehashes the actual source bytes whenever it opens that descriptor. No ZIP/GZIP, PNG copy, dataset rewrite or writes to /kaggle/input. Reads are bounded before hashing/decoding (PNG 1 MiB, dataset_lock 16 MiB, other E0 metadata 128 MiB; MNIST images container/payload 50 MiB, labels 1 MiB); these exceed the fixed dataset sizes but reject oversized/corrupt inputs without unbounded allocation. Original gzip MD5 is checked before decompression.

## Two phases, not one GPU session waiting on CPU I/O

1. Replace source input and import the matching E1_T4_Benchmark.ipynb. Keep only one source version attached. E1 source archive SHA or externally pinned source_manifest + all file hashes remain mandatory. E0 and MNIST inputs can remain extracted; auto-discovery accepts their four folders, or explicit paths.
2. CPU phase: select accelerator None, MODE='pilot', DATA_BENCHMARK=False, Run All (cells 2-5). Attach E0 plus the two MNIST inputs. It runs environment gate, E1 tests, then cpu_pipeline: full E0 integrity+train/val audit, direct MNIST preparation, pilot 240, and independent replay. Save the complete SESSION privately, including code, cpu/pilot, cpu/receipt.json, progress, logs, root ledger/receipt/hash index. Do not upload only a montage or a self-reported PASS JSON.
3. GPU phase: new hosted runtime with one T4 (CUDA0 only if two devices are allocated). Attach the same source release, the complete saved CPU SESSION, and the original MNIST raw/gzip inputs. Set MODE='benchmark', CPU_EVIDENCE=Path('/kaggle/input/<private-input>/<CPU-SESSION>'), keep DATA_BENCHMARK=False. No E0 PNG dataset is needed in this phase. Auto-discovery excludes the saved CPU SESSION so its code/source_manifest is not mistaken for a second active source. Run All again.

The GPU phase verifies every saved CPU artifact via its complete ledger, receipt and SHA index, binds source_manifest to the exact current release, checks E0 lock/provenance from the CPU run and canonical split-registry content against an independent pin. It freshly verifies MNIST bytes, reconstructs all 240 pilot images, checks image/config/manifest coverage, then runs 2 warmup+10 measured GPU steps. It does not trust a verified flag to skip checking used data. E0 PNGs are NOT used on GPU; the CPU report is a verified historical input snapshot, not a claim that E0 files were rehashed on GPU. Modified/missing CPU artifacts, mismatched source version or registry fail closed. No tuning on synthetic-test or real-test.

## Timings, progress, budgets and evidence

CPU progress.json has RUNNING/PASS/FAILED/INTERRUPTED per subphase plus completed file count. CPU receipt stores separate listing/hash times and phase times. Parent stage_results.json stores wall time, actual exit, sampled peak RSS and resources. Input verification+pilot timeout is 5,400 seconds on CPU only, with visible progress; cooperative subphase budgets are 3,600s full verification, 180s raw preparation, 900s pilot and 300s independent replay. A blocking filesystem call can only be interrupted by the parent timeout; this does not guarantee slow network/FUSE mounts finish. Environment/unit stages have 600 seconds each, optional CPU generation benchmark 1,800 seconds, GPU raw preparation/CPU evidence checks 300 seconds, GPU stage 900 seconds with an internal 600-second batch-boundary budget. No automatic retry with weaker verification or changed config.

DATA_BENCHMARK=True is allowed only in CPU phase and measures 240/480/960 subsets twice, generation separately from reconstruction. It never creates 120k. Forecasts are extrapolations, not observed full training time.

GPU report separates data loading, H2D, forward/loss, backward and optimizer; CPU/GPU environment, Linux RSS/HWM, allocated/reserved VRAM. It checks finite scores/gradients/weights and optimizer changes. No E1 accuracy is claimed. Low disk/RAM/VRAM, missing CUDA, NaN, subprocess error/timeout stop. No fallback CPU benchmark, batch reduction, package downgrade or training.

Root receipt is COMPLETE only after required stages and output hashes pass. Hard kernel kill leaves PREPARING/RUNNING or missing files; that is INCOMPLETE, never PASS. Verify again with experiments.e1.execution.verify_completed_session(path). Hashes are integrity evidence, not identity signatures. Keep private output before runtime reclamation. Normalizer paths in CPU metadata can point to the old runtime; GPU uses its newly supplied MNIST bytes, never those stale absolute paths.

## Global pip check is not E1 dependency health

Environment gate preserves stdout/stderr and original pip exit. Only parsed conflicts whose requester is bigframes/google-colab/dopamine-rl/moviepy/ydf/gradio, outside the E1 dependency closure, may be WARNING_UNRELATED/exit 1. No global pip PASS is claimed in that case. Essential metadata, NumPy/Torch bridge, Pillow/font/PNG, notebook display/schema, actual CapsNet fixture forward/backward/Adam, and CUDA smoke in benchmark mode must PASS. Unknown conflicts, missing/transitively incompatible dependencies and broken runtime/ABI fail. No package installation/downgrade is automatic. Local CLI without IPython is a diagnostic, not Kaggle acceptance.

## Compatibility limits

Existing --e0-zip CLI option also accepts a directory for E1 pilot/verification/CPU benchmark; --mnist-root accepts a folder or direct descriptor. Original ZIP remains supported with its exact hash. E1 training runner train.py is intentionally unchanged and its validation loader still expects ZIP when actually training; directory-based training/resume is NOT claimed or run by this T4-only delivery. The general training notebook is not the CPU/GPU acceptance workflow.

For raw folders, no original ZIP/GZIP checksum is fabricated: receipts say NOT VERIFIED for absent original containers and PASS only for checked payload. Empty/extra files, wrong lock or payload, linked paths and stale source are rejected. Do not attach old/new source inputs simultaneously; ambiguous discovery fails rather than guessing.

Reference: https://www.kaggle.com/docs/notebooks . Account quota, hosted Linux timings, GPU/OOM and hard VM interruption are NOT VERIFIED locally. No accuracy promise.


## Portable replay CPU → GPU (reference arithmetic v1)

Geometry now uses explicit FP32 reference arithmetic (`numeric.py`) instead of build-dependent
Torch affine/interpolate/grid_sample kernels. The augmentation parameters, RNG draws,
placement, sum_clip, labels and config are unchanged. Compiler contraction/rounding near
uint8 quantization boundaries can otherwise change one pixel; changing thread count is insufficient.

Replay verifies both the unchanged original PNG SHA-256 and exact regenerated uint8 pixels
(including a separate pixel SHA-256). A one-pixel difference fails. PNG recompression bytes
are not a pixel comparison: zlib builds may encode identical pixels differently. No Manifest
hash is rewritten and no numeric tolerance is accepted.

The previous CPU release is accepted only for source_manifest SHA-256
`f5a98ea4bf4de1039a9f86e53bda6c501af80b8d185406ef4f92f87516381eda`;
every declared source payload and completed-session ledger remains checked. Saved CPU code
is evidence only, never imported. New active source must match this notebook's pins.
Runtime caches (`__pycache__`, `.pyc`, `.pyo`, pytest/notebook caches) are not required evidence.
Meaningful source, logs, config, Manifest, PNG and receipts remain fail-closed.

### Fresh GPU session inputs

Use the new notebook and matching new e1-source.zip together. Set MODE='benchmark',
DATA_BENCHMARK=False. Set CODE_ZIP to the new source input, MNIST_IMAGES and MNIST_LABELS
to the two raw IDX files (hyphen and dot IDX names both supported), and CPU_EVIDENCE to
the completed **SESSION directory**, not its cpu/pilot subdirectory or ZIP. That directory
may be mounted under /kaggle/input or safely extracted under /kaggle/working. Keep originals
unchanged. E0_ZIP is unnecessary in benchmark mode. Select one T4; Run All.
The default remains MODE='pilot'. No epoch training/120k generation is enabled.

Local CPU replay and transition validation are not a completed Kaggle GPU benchmark.
GPU timing, VRAM and CUDA functional checks require the actual hosted T4 run.
