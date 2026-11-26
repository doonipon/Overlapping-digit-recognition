"""Điều phối nhiều epoch, chọn best theo validation và hỗ trợ resume."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from pickle import UnpicklingError
from time import perf_counter
from typing import Any

from torch import Tensor, nn
import torch

from .checkpoint import (
    _atomic_torch_save,
    create_checkpoint,
    _compare_expected_metadata,
    save_epoch_checkpoints,
    validate_checkpoint,
)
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


def _read_run_checkpoint(path: str | Path) -> dict[str, Any]:
    """Nạp và kiểm tra checkpoint tin cậy của run."""
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (EOFError, IndexError, RuntimeError, UnpicklingError) as error:
        raise ValueError(f"Cannot read checkpoint {Path(path).name}") from error
    return validate_checkpoint(payload)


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
    on_restore: Callable[[Mapping[str, Any]], None] | None = None,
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

    directory = Path(checkpoint_dir)
    best_path = directory / "best.pt"
    last_path = directory / "last.pt"
    if resume_from is None and (best_path.exists() or last_path.exists()):
        raise FileExistsError("Use a fresh checkpoint directory or resume from last.pt")

    first_epoch = 1
    best_epoch = None
    completed_history: list[dict[str, Any]] = []
    best_accuracy = -1.0
    best_checkpoint: Path | None = None
    if resume_from is not None:
        expected = dict(metadata)
        expected["seed"] = seed
        if Path(resume_from).resolve() != last_path.resolve() and last_path.exists():
            raise ValueError("Resume from the current last.pt to preserve the latest run")
        restored = _read_run_checkpoint(resume_from)
        _compare_expected_metadata(restored, expected)
        first_epoch = restored["epoch"] + 1
        best_accuracy = float(restored["best_val_all_label_accuracy"])
        # Last ghi epoch tốt nhất để kiểm tra best và khôi phục khi lần ghi
        # best bị gián đoạn ngay sau khi last đã được lưu.
        best_epoch = restored.get("best_epoch")
        completed_history = list(restored.get("history", []))
        if restored["run_id"] != run_id:
            raise ValueError("Checkpoint run_id does not match the requested run")
        if restored["code_commit"] != code_commit:
            raise ValueError("Checkpoint code_commit does not match the current source")
        best = None
        if best_path.is_file():
            best = _read_run_checkpoint(best_path)
            for field in (*expected, "run_id", "code_commit"):
                if best[field] != restored[field]:
                    raise ValueError(f"Best checkpoint does not match last checkpoint: {field}")
        if best is None or best["best_val_all_label_accuracy"] < best_accuracy:
            # Chỉ tái tạo best nếu history xác nhận chính epoch của last lập best.
            if (best_epoch != restored["epoch"] or not completed_history
                    or completed_history[-1]["epoch"] != best_epoch
                    or completed_history[-1]["is_best"] is not True
                    or completed_history[-1]["validation"]["all_label_accuracy"] != best_accuracy
                    or (best is not None and best["epoch"] >= best_epoch)):
                raise ValueError("Cannot recover the best checkpoint from this last checkpoint")
            _atomic_torch_save(restored, best_path)
            best = restored
        if (best["best_val_all_label_accuracy"] != best_accuracy
                or best["epoch"] > restored["epoch"]
                or (best_epoch is not None and best["epoch"] != best_epoch)):
            raise ValueError("Best checkpoint epoch or validation metric does not match last checkpoint")
        best_epoch = best["epoch"]
        best_checkpoint = best_path
        # Kiểm tra xong metadata cặp checkpoint rồi mới nạp state.
        model.load_state_dict(restored["model_state"])
        optimizer.load_state_dict(restored["optimizer_state"])
        if on_restore is not None:
            on_restore(restored)

    history: list[dict[str, Any]] = []
    last_checkpoint = Path(resume_from) if resume_from is not None else None

    for epoch_number in range(first_epoch, epochs + 1):
        started = perf_counter()
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, loss_fn, device, capsule_lengths_fn
        )
        validation_metrics = validate_one_epoch(
            model, validation_loader, loss_fn, device, capsule_lengths_fn
        )

        current_accuracy = float(validation_metrics["all_label_accuracy"])
        is_best = current_accuracy > best_accuracy
        # Dùng strict > để giữ checkpoint cũ khi accuracy bằng nhau.
        if is_best:
            best_accuracy = current_accuracy
            best_epoch = epoch_number
        row = {
            "epoch": epoch_number,
            "train": train_metrics,
            "validation": validation_metrics,
            "is_best": is_best,
            "seconds": perf_counter() - started,
        }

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
        checkpoint["best_epoch"] = best_epoch
        checkpoint["history"] = completed_history + history + [row]
        saved = save_epoch_checkpoints(checkpoint, checkpoint_dir, is_best=is_best)
        last_checkpoint = saved["last"]
        if is_best:
            best_checkpoint = saved["best"]

        history.append(row)

    return {
        "history": history,
        "full_history": completed_history + history,
        "best_val_all_label_accuracy": best_accuracy,
        "best_checkpoint": best_checkpoint,
        "last_checkpoint": last_checkpoint,
        "last_completed_epoch": first_epoch + len(history) - 1 if history else first_epoch - 1,
    }
