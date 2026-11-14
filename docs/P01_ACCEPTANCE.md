# P01 acceptance and interface decisions

Repository owner and team lead `doonipon` ratified these three interfaces for P01. Owner sign-off closes the interface decision for this acceptance. The output remains one or two digit labels, with no separated digit images.

## Manifest v1

[DATA.md](DATA.md) section 4 defines the required fields, types and nullability. Use UTF-8 JSONL with one object per sample. The following rules apply together:

- `schema_version`, `dataset_version` and `sample_id` are nonempty strings. Sample IDs are unique within a dataset version. `split` is train/val/test and `domain` is synthetic/real.
- `labels` is an array of one or two integers in 0–9, sorted and preserving repetitions. `class_id` is the corresponding integer in 0–64 and `digit_count` equals the array length. Booleans are invalid as integers.
- `source_ids` is an array of nonempty strings. Synthetic uses one canonical MNIST ID per digit, with distinct sources for a pair. IDs use the original partition and a valid index. Synthetic `source_group` is null. Real uses one original image ID and a string group or null when unknown. Check source/group isolation across splits at dataset level.
- Synthetic uses a nonnegative integer `seed` and integer coordinate pairs `offsets` bounded by config. Both are null for real. `blend_mode` is sum_clip for a synthetic pair and null for singles and real.
- `overlap_ratio` is finite in [0,1] and `overlap_bin` follows DATA.md for synthetic pairs with valid masks. Both are null otherwise. The pilot extension `overlap_pixels` is a nonnegative integer when recorded for a pair, otherwise null.
- `config_id` is a relative path to immutable JSON accompanying the Manifest. `image_path` is relative and required for real, and may be null for reconstructible synthetic samples.
- `label_status` is pending/verified/excluded. `exclusion_reason` is nonempty only for excluded and null otherwise. Use verified examples for locked training/evaluation sets.
- Increment the schema version for field/type/semantic changes and the dataset version for changes to locked data or generation config.

## Checkpoint v1

Save trusted PyTorch dictionaries as `best.pt` and `last.pt` outside Git.

| Field | Type and meaning |
| --- | --- |
| `checkpoint_version` | String "1" |
| `model_state`, `optimizer_state` | PyTorch state dictionaries |
| `epoch`, `seed` | Nonnegative integers. Epoch counts completed epochs |
| `best_val_all_label_accuracy` | Finite number in [0,1] |
| `run_id`, `code_commit` | Nonempty run ID and full Git commit SHA |
| `config`, `preprocessing` | Dictionaries for model/training and input preprocessing |
| `input_size` | Three positive integers [channels,height,width] |
| `dataset_version`, `manifest_hash` | Dataset version string and SHA-256 hex of the exact Manifest bytes. For multiple split manifests, config records each path and hash |
| `class_mapping_version` | Full Git SHA of the mapping. The pilot pins `62a73751767c026b6b163226072d9e9fa7381a13` |

Select best using validation all-label accuracy. Resume from last at the epoch boundary. Verify checkpoint version, mapping, input size and preprocessing before inference, and verify the manifest/config on resume. Read input dimensions from the checkpoint.

## Prediction CSV v1

Use UTF-8 CSV with header `run_id,sample_id,true_class_id,pred_class_id,inference_ms,status`.

| Column | Type and meaning |
| --- | --- |
| `run_id`, `sample_id` | Nonempty strings forming a unique pair |
| `true_class_id` | Integer 0–64 copied from evaluation Manifest |
| `pred_class_id` | Integer 0–64 on success, empty on error |
| `inference_ms` | Nonnegative finite number on success, may be empty on error |
| `status` | ok or error |

Emit one row per evaluation sample. Count errors as incorrect. Decode the prediction with the checkpoint mapping, including repetitions, e.g. class 37 gives [3,3]. Demo inference does not require true labels. Store optional class scores separately.

Join by sample ID within the dataset pinned by the run. The run ID links CSV to checkpoint/config and therefore to dataset version, Manifest hash, mapping and preprocessing.

## Input specification and Colab benchmark

Owner decision for P01: 36×36 grayscale, one channel, with PyTorch batch shape `N×1×36×36` and per-sample shape `1×36×36`. Batch size 32 is the benchmark setting. The model batch dimension is variable. The pilot dataset and preprocessing pipeline already use this image shape.

The owner supplied these values from the hosted Colab `report.json`. The benchmark used a small CNN proxy with one warmup step and one epoch on 130 pilot samples. CapsNet runtime and memory remain separate measurements.

| Metric | Reported value |
| --- | --- |
| Runtime | 72.976635323 seconds |
| Peak RSS | 702.890625 MiB |
| Current RSS | 703.08984375 MiB |
| Batch size | 32 |
| Median batch | 0.031763061 seconds |
| One epoch | 0.149775043 seconds |
| Device | CPU |
| PyTorch | 2.14.1+cpu |
| GPU | None |

RSS values are transcribed as reported. The reported current RSS exceeds the reported peak RSS, so the peak should not be treated as a memory bound.

## Acceptance record

| Item | Result |
| --- | --- |
| Source, loader, format, citation and storage | PASS. See DATA.md |
| Hosted Colab pilot | PASS per owner evidence summary, 130 images across 65 classes |
| Drive and checksums | PASS per owner evidence summary, two separate sessions with 132 matching SHA-256 checksums each |
| Synthetic MNIST QA | PASS. Owner `doonipon` inspected all 130 images in the Colab montage and accepted samples 75 [3,7] and 113 [1,1] in the QA record |
| Real handwritten single-digit QA | PASS, confirmed by owner `doonipon` |
| Real handwritten two-digit QA | PASS, confirmed by owner `doonipon` |
| Benchmark | PASS for the 36×36 CNN proxy. See the reported Colab measurements above |
| Three interfaces | Ratified by owner for this acceptance |
| Input specification | PASS. Owner `doonipon` locked the input specification above based on pilot QA and the Colab benchmark |

Runner commit: `e42a3e6240629078bab8123291ac7923e06f2c21`.
Pilot provenance: `be179e1fa7ea17202c220030278c46b599c1880f`.
