"""Điều phối nhiều epoch, chọn best theo validation và hỗ trợ resume."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from torch import Tensor, nn
import torch

from .checkpoint import create_checkpoint, load_checkpoint, save_epoch_checkpoints
from .engine import train_one_epoch, validate_one_epoch


_REQUIRED_METADATA = {
    "seed",
    "run_id",
    "code_commit",
    "config",
    "preprocessing",
    "input_size",
    "dataset_version",
    "manifest_hash",
    "class_mapping_version",
}


def fit(
    *,
    model: nn.Module,
    train_loader: Iterable,
    validation_loader: Iterable,
    optimizer: torch.optim.Optimizer,
    loss_fn: Callable[[Tensor, Tensor], Tensor],
    capsule_lengths_fn: Callable[[Tensor], Tensor],
    device: str | torch.device,
    epochs: int,
    checkpoint_dir: str | Path,
    checkpoint_metadata: Mapping[str, Any],
    resume_from: str | Path | None = None,
) -> dict[str, Any]:
    """Huấn luyện nhiều epoch, lưu last mỗi epoch và best theo accuracy validation.

    Trường epoch trong checkpoint là số epoch đã hoàn tất (bắt đầu từ 1).
    Khi resume, epoch kế tiếp luôn là epoch đã lưu + 1. Không dùng test để
    chọn checkpoint hoặc điều chỉnh cấu hình.
    """
    if type(epochs) is not int or epochs < 1:
        raise ValueError("epochs phải là số nguyên dương")
    missing = _REQUIRED_METADATA - set(checkpoint_metadata)
    if missing:
        raise ValueError(f"checkpoint_metadata thiếu trường: {sorted(missing)}")

    target_device = torch.device(device)
    model.to(target_device)

    metadata = dict(checkpoint_metadata)
    seed = metadata.pop("seed")
    run_id = metadata.pop("run_id")
    code_commit = metadata.pop("code_commit")

    first_epoch = 1
    best_accuracy = -1.0
    best_checkpoint: Path | None = None
    if resume_from is not None:
        expected = dict(metadata)
        expected["seed"] = seed
        restored = load_checkpoint(
            resume_from,
            model=model,
            optimizer=optimizer,
            device=device,
            expected_metadata=expected,
        )
        first_epoch = restored["epoch"] + 1
        best_accuracy = float(restored["best_val_all_label_accuracy"])
        # Khi resume, giữ lại đường dẫn best đã tạo ở epoch trước.
        existing_best = Path(checkpoint_dir) / "best.pt"
        if existing_best.is_file():
            best_checkpoint = existing_best
        else:
            raise FileNotFoundError(
                "Không tìm thấy best.pt khi resume; không thể bảo đảm checkpoint tốt nhất"
            )

    history: list[dict[str, Any]] = []
    last_checkpoint: Path | None = None
    
    for epoch_number in range(first_epoch, epochs + 1):
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, loss_fn, device, capsule_lengths_fn
        )
        validation_metrics = validate_one_epoch(
            model, validation_loader, loss_fn, device, capsule_lengths_fn
        )

        current_accuracy = float(validation_metrics["all_label_accuracy"])
        is_best = current_accuracy > best_accuracy
        if is_best:
            best_accuracy = current_accuracy

        checkpoint = create_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=epoch_number,
            seed=seed,
            best_val_all_label_accuracy=best_accuracy,
            run_id=run_id,
            code_commit=code_commit,
            **metadata,
        )
        saved = save_epoch_checkpoints(checkpoint, checkpoint_dir, is_best=is_best)
        last_checkpoint = saved["last"]
        if is_best:
            best_checkpoint = saved["best"]

        history.append({
            "epoch": epoch_number,
            "train": train_metrics,
            "validation": validation_metrics,
            "is_best": is_best,
        })

    return {
        "history": history,
        "best_val_all_label_accuracy": best_accuracy,
        "best_checkpoint": best_checkpoint,
        "last_checkpoint": last_checkpoint,
        "last_completed_epoch": first_epoch + len(history) - 1 if history else first_epoch - 1,
    }
