"""Kiểm tra một batch qua cùng engine dùng cho pilot."""

from collections.abc import Sequence
from random import Random
from time import perf_counter

import torch
from torch import Tensor, nn

from overlap_digits.labels import encode_labels, normalize_labels

from .engine import train_one_epoch, validate_one_epoch


def smoke_test(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_fn,
    capsule_lengths_fn,
    batch: tuple[Tensor, Tensor],
    device: str | torch.device,
) -> dict:
    """Chạy một bước train và validation, kiểm tra gradient, weights và shapes.

    Batch có ảnh [N,1,36,36] và nhãn [N]. Validation ở đây chỉ kiểm tra
    state bằng cùng batch. Trả số liệu chẩn đoán; ném lỗi nếu kiểm tra thất bại.
    """
    images, class_ids = batch
    if images.dtype != torch.float32 or class_ids.dtype != torch.long:
        raise ValueError("Smoke test requires float32 images and int64 class IDs")
    started = perf_counter()
    model.to(device)
    previous = {name: value.detach().clone() for name, value in model.named_parameters()}
    shapes = []

    def observe_shapes(capsules: Tensor) -> Tensor:
        scores = capsule_lengths_fn(capsules)
        shapes.append({"capsules": list(capsules.shape), "scores": list(scores.shape)})
        return scores

    train = train_one_epoch(model, [batch], optimizer, loss_fn, device, observe_shapes)
    parameters = {
        name: {
            "gradient_finite": value.grad is not None and bool(value.grad.isfinite().all()),
            "gradient_nonzero": value.grad is not None and bool(value.grad.count_nonzero()),
            "updated": not torch.equal(previous[name], value),
        }
        for name, value in model.named_parameters() if value.requires_grad
    }

    # Bao gồm buffers để phát hiện state bị đổi dù không gọi optimizer.
    before_validation = {name: value.clone() for name, value in model.state_dict().items()}
    validation = validate_one_epoch(model, [batch], loss_fn, device, observe_shapes)
    unchanged = all(
        torch.equal(before_validation[name], value) for name, value in model.state_dict().items()
    )
    if not parameters or not unchanged or not all(all(checks.values()) for checks in parameters.values()):
        raise RuntimeError("Smoke test failed: inspect gradient, parameter updates and validation state")
    return {
        "inputs": {"images": list(images.shape), "class_ids": list(class_ids.shape),
                   "image_dtype": str(images.dtype), "class_dtype": str(class_ids.dtype)},
        "train": train, "validation_state_check": validation, "shapes": shapes,
        "parameters": parameters, "validation_unchanged": unchanged,
        "seconds": perf_counter() - started,
    }

def select_overfit_samples(records: Sequence[dict], *, seed: int = 42) -> list[dict]:
    """Chọn tám mẫu train đã duyệt theo tỷ lệ 2/4/2, mỗi ảnh một lớp.

    Kết quả theo thứ tự batch, có index gốc để tạo Subset. Nếu một nhóm
    không đủ lớp riêng biệt, dừng trước khi chạy optimizer.
    """
    groups = {"single": {}, "different": {}, "repeated": {}}
    seen_ids = set()
    ordered = sorted(
        ((index, row) for index, row in enumerate(records)
         if row["split"] == "train" and row["label_status"] == "verified"),
        key=lambda item: item[1]["sample_id"],
    )
    for index, row in ordered:
        sample_id, class_id = row["sample_id"], row["class_id"]
        if sample_id in seen_ids:
            raise ValueError(f"Duplicate train sample ID: {sample_id}")
        seen_ids.add(sample_id)
        labels = normalize_labels(row["labels"])
        if row["digit_count"] != len(labels) or encode_labels(labels) != class_id:
            raise ValueError(f"Invalid label mapping for {sample_id}")
        group = "single" if len(labels) == 1 else "repeated" if labels[0] == labels[1] else "different"
        groups[group].setdefault(class_id, []).append({
            "index": index, "sample_id": sample_id, "class_id": class_id,
            "labels": labels, "group": group,
        })

    # Dùng RNG riêng để hoán vị lớp và chọn ảnh mà không đổi seed train.
    rng = Random(seed)
    selection = []
    for group, quota in (("single", 2), ("different", 4), ("repeated", 2)):
        by_class = groups[group]
        if len(by_class) < quota:
            raise ValueError(f"Overfit group '{group}' requires {quota} distinct verified train classes; got {len(by_class)}")
        for class_id in rng.sample(sorted(by_class), quota):
            selection.append(rng.choice(by_class[class_id]))
    return selection
