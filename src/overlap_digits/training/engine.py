"""Vòng lặp train/validation dùng giao diện capsule đã thống nhất của P03."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import torch
from torch import Tensor, nn


CAPSULE_SHAPE = (65, 16)
SCORE_SHAPE = (65,)


def _unpack_batch(batch: Any) -> tuple[Tensor, Tensor]:
    """Lấy ảnh và class_id từ batch dạng tuple/list hoặc mapping.

    DataLoader tiêu chuẩn thường trả về (images, class_ids). Mapping được hỗ
    trợ để thuận tiện khi Dataset của nhóm trả về dictionary.
    """
    if isinstance(batch, Mapping):
        images = batch.get("image", batch.get("images"))
        class_ids = batch.get("class_id", batch.get("class_ids"))
    elif isinstance(batch, (tuple, list)) and len(batch) >= 2:
        images, class_ids = batch[0], batch[1]
    else:
        raise TypeError("Mỗi batch phải là (images, class_ids) hoặc mapping tương ứng")

    if not isinstance(images, Tensor) or not isinstance(class_ids, Tensor):
        raise TypeError("images và class_ids phải là torch.Tensor")
    return images, class_ids


def _prepare_batch(batch: Any, device: torch.device) -> tuple[Tensor, Tensor]:
    """Chuyển batch sang device và xác thực nhãn class_id thuộc 0..64."""
    images, class_ids = _unpack_batch(batch)
    if images.ndim != 4 or images.shape[1:] != (1, 36, 36):
        raise ValueError("images phải có shape [N,1,36,36]")
    if class_ids.ndim != 1 or class_ids.shape[0] != images.shape[0]:
        raise ValueError("class_ids phải có shape [N] và cùng batch size với images")
    if class_ids.dtype == torch.bool or class_ids.is_floating_point() or class_ids.is_complex():
        raise TypeError("class_ids phải là tensor số nguyên")
    images = images.to(device=device, dtype=torch.float32)
    if not torch.isfinite(images).all() or ((images < 0) | (images > 1)).any():
        raise ValueError("images must be finite and in [0,1]")
    class_ids = class_ids.to(device=device, dtype=torch.long)
    if class_ids.numel() == 0:
        raise ValueError("Batch không được rỗng")
    if torch.any((class_ids < 0) | (class_ids >= 65)).item():
        raise ValueError("class_id phải nằm trong khoảng 0..64")
    return images, class_ids


def _get_scores(
    model: nn.Module,
    images: Tensor,
    capsule_lengths_fn: Callable[[Tensor], Tensor],
) -> Tensor:
    """Đổi capsule vectors [N,65,16] thành scores [N,65] đúng một lần.

    Hàm capsule_lengths được truyền từ P03; P04 không tự cài lại phép tính
    chuẩn L2 và không áp dụng Softmax lên scores.
    """
    capsules = model(images)
    if not isinstance(capsules, Tensor):
        raise TypeError("CapsNet phải trả về một torch.Tensor capsule")
    if capsules.ndim != 3 or tuple(capsules.shape[1:]) != CAPSULE_SHAPE:
        raise ValueError("CapsNet phải trả capsule vectors có shape [N,65,16]")
    scores = capsule_lengths_fn(capsules)
    if not isinstance(scores, Tensor):
        raise TypeError("capsule_lengths phải trả về torch.Tensor")
    if scores.ndim != 2 or tuple(scores.shape[1:]) != SCORE_SHAPE:
        raise ValueError("capsule_lengths phải trả scores có shape [N,65]")
    if scores.shape[0] != images.shape[0]:
        raise ValueError("Số scores phải bằng batch size")
    if not torch.isfinite(scores).all().item():
        raise FloatingPointError("Scores chứa NaN hoặc vô cực")
    return scores


def _validate_loss(loss: Tensor) -> None:
    """Đảm bảo Margin Loss trả về một scalar hữu hạn."""
    if not isinstance(loss, Tensor) or loss.ndim != 0:
        raise ValueError("loss_fn phải trả về một scalar Tensor")
    if not torch.isfinite(loss).item():
        raise FloatingPointError("Loss chứa NaN hoặc vô cực")


def _run_epoch(
    model: nn.Module,
    dataloader: Iterable,
    loss_fn: Callable[[Tensor, Tensor], Tensor],
    device: str | torch.device,
    capsule_lengths_fn: Callable[[Tensor], Tensor],
    optimizer: torch.optim.Optimizer | None,
) -> dict[str, float | int]:
    """Chạy một epoch; optimizer=None tương ứng validation không cập nhật trọng số."""
    target_device = torch.device(device)
    model.to(target_device)
    is_training = optimizer is not None
    # Chế độ train/eval quyết định hành vi của các lớp có trạng thái.
    model.train(is_training)

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    # Validation chỉ đo dự đoán nên không cần lưu đồ thị gradient.
    context = torch.enable_grad() if is_training else torch.no_grad()
    with context:
        for batch in dataloader:
            images, class_ids = _prepare_batch(batch, target_device)
            if is_training:
                # Mỗi bước dùng gradient của batch hiện tại.
                optimizer.zero_grad(set_to_none=True)

            # Forward tạo [N,65,16]; độ dài capsule cho [N,65] để tính loss.
            scores = _get_scores(model, images, capsule_lengths_fn)
            loss = loss_fn(scores, class_ids)
            _validate_loss(loss)

            if is_training:
                # Backward tính đạo hàm của loss theo từng trọng số.
                loss.backward()
                for parameter in model.parameters():
                    if parameter.grad is not None and not torch.isfinite(parameter.grad).all().item():
                        raise FloatingPointError("Gradient chứa NaN hoặc vô cực")
                # Optimizer áp dụng gradient đã kiểm tra để cập nhật trọng số.
                optimizer.step()

            # Đổi mean batch thành tổng trước khi cộng để batch cuối có trọng số đúng.
            batch_size = int(class_ids.shape[0])
            total_loss += float(loss.detach().item()) * batch_size
            total_correct += int((scores.detach().argmax(dim=1) == class_ids).sum().item())
            total_samples += batch_size

    if total_samples == 0:
        raise ValueError("DataLoader không có mẫu nào")

    return {
        "loss": total_loss / total_samples,
        "all_label_accuracy": total_correct / total_samples,
        "sample_count": total_samples,
    }


def train_one_epoch(
    model: nn.Module,
    dataloader: Iterable,
    optimizer: torch.optim.Optimizer,
    loss_fn: Callable[[Tensor, Tensor], Tensor],
    device: str | torch.device,
    capsule_lengths_fn: Callable[[Tensor], Tensor],
) -> dict[str, float | int]:
    """Huấn luyện một epoch bằng scores capsule và Margin Loss của P03."""
    return _run_epoch(model, dataloader, loss_fn, device, capsule_lengths_fn, optimizer)


def validate_one_epoch(
    model: nn.Module,
    dataloader: Iterable,
    loss_fn: Callable[[Tensor, Tensor], Tensor],
    device: str | torch.device,
    capsule_lengths_fn: Callable[[Tensor], Tensor],
) -> dict[str, float | int]:
    """Đánh giá một epoch; không tính gradient và không cập nhật optimizer."""
    return _run_epoch(model, dataloader, loss_fn, device, capsule_lengths_fn, None)
