"""Lưu, kiểm tra và khôi phục checkpoint theo hợp đồng P01 v1."""

from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn


CHECKPOINT_VERSION = "1"
_REQUIRED_FIELDS = {
    "checkpoint_version",
    "model_state",
    "optimizer_state",
    "epoch",
    "seed",
    "best_val_all_label_accuracy",
    "run_id",
    "code_commit",
    "config",
    "preprocessing",
    "input_size",
    "dataset_version",
    "manifest_hash",
    "class_mapping_version",
}
_SHA256_LENGTH = 64


def _nonempty_string(value: Any, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} phải là chuỗi không rỗng")


def _validate_sha256(value: Any, field: str) -> None:
    _nonempty_string(value, field)
    if len(value) != _SHA256_LENGTH or any(ch not in "0123456789abcdef" for ch in value.lower()):
        raise ValueError(f"{field} phải là chuỗi SHA-256 gồm 64 ký tự hex")


def validate_checkpoint(checkpoint: Mapping[str, Any]) -> dict[str, Any]:
    """Kiểm tra cấu trúc và các trường bắt buộc của checkpoint v1."""
    if not isinstance(checkpoint, Mapping):
        raise TypeError("checkpoint phải là một mapping")
    missing = _REQUIRED_FIELDS - set(checkpoint)
    if missing:
        raise ValueError(f"Checkpoint thiếu trường: {sorted(missing)}")
    if checkpoint["checkpoint_version"] != CHECKPOINT_VERSION:
        raise ValueError("Phiên bản checkpoint không được hỗ trợ")

    for field in ("epoch", "seed"):
        value = checkpoint[field]
        if type(value) is not int or value < 0:
            raise ValueError(f"{field} phải là số nguyên không âm")

    accuracy = checkpoint["best_val_all_label_accuracy"]
    if isinstance(accuracy, bool) or not isinstance(accuracy, (int, float)):
        raise TypeError("best_val_all_label_accuracy phải là số")
    if not math.isfinite(accuracy) or not 0.0 <= accuracy <= 1.0:
        raise ValueError("best_val_all_label_accuracy phải nằm trong [0,1]")

    for field in ("run_id", "code_commit", "dataset_version", "class_mapping_version"):
        _nonempty_string(checkpoint[field], field)
    _validate_sha256(checkpoint["manifest_hash"], "manifest_hash")
    if len(checkpoint["code_commit"]) != 40 or any(
        ch not in "0123456789abcdef" for ch in checkpoint["code_commit"].lower()
    ):
        raise ValueError("code_commit phải là Git commit SHA đầy đủ gồm 40 ký tự hex")
    if len(checkpoint["class_mapping_version"]) != 40 or any(
        ch not in "0123456789abcdef" for ch in checkpoint["class_mapping_version"].lower()
    ):
        raise ValueError("class_mapping_version phải là Git commit SHA đầy đủ gồm 40 ký tự hex")

    for field in ("model_state", "optimizer_state", "config", "preprocessing"):
        if not isinstance(checkpoint[field], Mapping):
            raise TypeError(f"{field} phải là mapping/dictionary")

    input_size = checkpoint["input_size"]
    if (
        not isinstance(input_size, (list, tuple))
        or len(input_size) != 3
        or any(type(value) is not int or value <= 0 for value in input_size)
    ):
        raise ValueError("input_size phải gồm ba số nguyên dương [channels,height,width]")

    if "best_epoch" in checkpoint:
        best_epoch = checkpoint["best_epoch"]
        if type(best_epoch) is not int or not 1 <= best_epoch <= checkpoint["epoch"]:
            raise ValueError("best_epoch must refer to a completed epoch")

    return dict(checkpoint)


def create_checkpoint(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    seed: int,
    best_val_all_label_accuracy: float,
    run_id: str,
    code_commit: str,
    config: Mapping[str, Any],
    preprocessing: Mapping[str, Any],
    input_size: list[int] | tuple[int, int, int],
    dataset_version: str,
    manifest_hash: str,
    class_mapping_version: str,
) -> dict[str, Any]:
    """Đóng gói đủ metadata v1; epoch là số epoch đã hoàn thành."""
    # Model state_dict giữ trọng số và buffers. Optimizer state_dict giữ
    # cả moment của Adam, cần thiết để bước cập nhật tiếp tục sau resume.
    checkpoint = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "epoch": epoch,
        "seed": seed,
        "best_val_all_label_accuracy": best_val_all_label_accuracy,
        "run_id": run_id,
        "code_commit": code_commit,
        "config": dict(config),
        "preprocessing": dict(preprocessing),
        "input_size": list(input_size),
        "dataset_version": dataset_version,
        "manifest_hash": manifest_hash,
        "class_mapping_version": class_mapping_version,
    }
    return validate_checkpoint(checkpoint)


def _atomic_torch_save(checkpoint: Mapping[str, Any], path: str | Path) -> Path:
    """Ghi tệp tạm cùng thư mục rồi thay thế nguyên tử để tránh checkpoint dở dang."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{target.name}.",
            suffix=".tmp",
            dir=target.parent,
            delete=False,
        ) as temporary:
            temporary_path = temporary.name
        torch.save(dict(checkpoint), temporary_path)
        os.replace(temporary_path, target)
    except Exception:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)
        raise
    return target


def save_epoch_checkpoints(
    checkpoint: Mapping[str, Any],
    checkpoint_dir: str | Path,
    *,
    is_best: bool,
) -> dict[str, Path]:
    """Luôn cập nhật last.pt; chỉ cập nhật best.pt khi validation tốt hơn."""
    checked = validate_checkpoint(checkpoint)
    directory = Path(checkpoint_dir)
    saved = {"last": _atomic_torch_save(checked, directory / "last.pt")}
    if is_best:
        saved["best"] = _atomic_torch_save(checked, directory / "best.pt")
    return saved



def validate_inference_metadata(
    checkpoint: Mapping[str, Any],
    *,
    class_mapping_version: str,
    input_size: list[int] | tuple[int, int, int],
    preprocessing: Mapping[str, Any],
) -> dict[str, Any]:
    """Xác thực checkpoint và metadata bắt buộc trước khi suy luận ảnh mới.

    Không tự đoán mapping, kích thước ảnh hoặc preprocessing: bên gọi phải
    cung cấp các giá trị mong đợi từ môi trường suy luận đã được cấu hình.
    """
    checked = validate_checkpoint(checkpoint)
    expected = {
        "class_mapping_version": class_mapping_version,
        "input_size": list(input_size),
        "preprocessing": dict(preprocessing),
    }
    for field, value in expected.items():
        if checked[field] != value:
            raise ValueError(
                f"Checkpoint không khớp {field}; từ chối inference để tránh sai mapping/đầu vào"
            )
    return checked


def load_model_for_inference(
    path: str | Path,
    *,
    model: nn.Module,
    device: str | torch.device = "cpu",
    class_mapping_version: str,
    input_size: list[int] | tuple[int, int, int],
    preprocessing: Mapping[str, Any],
) -> dict[str, Any]:
    """Nạp trọng số model sau khi kiểm tra version, mapping, size và preprocessing."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    checked = validate_inference_metadata(
        checkpoint,
        class_mapping_version=class_mapping_version,
        input_size=input_size,
        preprocessing=preprocessing,
    )
    model.to(torch.device(device))
    model.load_state_dict(checked["model_state"])
    model.eval()
    return checked


def _compare_expected_metadata(
    checkpoint: Mapping[str, Any],
    expected_metadata: Mapping[str, Any],
) -> None:
    """Đối chiếu cấu hình/dữ liệu/mapping trước khi cho phép resume."""
    allowed_fields = {
        "config",
        "preprocessing",
        "input_size",
        "dataset_version",
        "manifest_hash",
        "class_mapping_version",
        "seed",
        "code_commit",
        "run_id",
    }
    unknown = set(expected_metadata) - allowed_fields
    if unknown:
        raise ValueError(f"Trường expected_metadata không được hỗ trợ: {sorted(unknown)}")
    for field, expected in expected_metadata.items():
        actual = checkpoint[field]
        if actual != expected:
            raise ValueError(f"Checkpoint không khớp {field}; không thể resume an toàn")


def load_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: str | torch.device = "cpu",
    expected_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Khôi phục model/optimizer và kiểm tra metadata trước khi resume.

    Chỉ nạp checkpoint do chính dự án tạo và tin cậy; không nạp tệp từ nguồn lạ.
    Giá trị epoch trong checkpoint là số epoch đã hoàn tất; epoch kế tiếp là
    checkpoint['epoch'] + 1.
    """
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    checked = validate_checkpoint(checkpoint)
    if expected_metadata is not None:
        _compare_expected_metadata(checked, expected_metadata)
    model.load_state_dict(checked["model_state"])
    optimizer.load_state_dict(checked["optimizer_state"])
    return checked
