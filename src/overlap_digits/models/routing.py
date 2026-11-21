"""Tầng DigitCaps của P03.

PrimaryCaps cung cấp [N,800,8]; DigitCaps trả [N,65,16].
Độ dài capsule là điểm số lớp. Giải mã giữ nhãn lặp, không tách ảnh.
Gradient truyền qua cả ba vòng routing.
"""

import math

import torch
from torch import Tensor, nn

from overlap_digits.labels import CLASS_COUNT, decode_class_id


def _check_float(value: Tensor) -> None:
    if not isinstance(value, Tensor) or not value.is_floating_point():
        raise TypeError("expected a floating point torch.Tensor")


def _check_epsilon(eps: float) -> None:
    if isinstance(eps, bool) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be positive and finite")


def squash(vectors: Tensor, eps: float = 1e-8) -> Tensor:
    """Co vector theo chiều cuối: ||s||²/(1+||s||²) × s/sqrt(||s||²+eps).

    Epsilon bảo vệ mẫu số; vector không cho đầu ra không và gradient hữu hạn.
    FP16 tính trung gian bằng FP32 để epsilon không bị làm tròn về không.
    Đầu ra giữ nguyên dtype và thiết bị của đầu vào.
    """
    _check_float(vectors)
    _check_epsilon(eps)
    work_vectors = vectors.float() if vectors.dtype == torch.float16 else vectors
    squared_norm = work_vectors.square().sum(dim=-1, keepdim=True)
    output = squared_norm / (1 + squared_norm) * work_vectors / torch.sqrt(squared_norm + eps)
    return output.to(dtype=vectors.dtype)


def dynamic_routing(
    votes: Tensor,
    iterations: int = 3,
    eps: float = 1e-8,
    *,
    return_couplings: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Định tuyến votes [N,I,65,16] tới 65 capsule lớp, mặc định ba vòng.

    Hệ số tùy chọn [N,I,65] được dùng trong tổng có trọng số ở vòng cuối.
    Logits khởi tạo lại mỗi lần gọi, cùng thiết bị và kiểu dữ liệu với votes.
    """
    _check_float(votes)
    _check_epsilon(eps)
    if votes.ndim != 4 or votes.shape[2:] != (CLASS_COUNT, 16) or votes.shape[1] < 1:
        raise ValueError("votes must have shape [N,I,65,16] with I > 0")
    if type(iterations) is not int or iterations < 1:
        raise ValueError("iterations must be a positive Python integer")
    logits = votes.new_zeros(votes.shape[:-1])
    for iteration in range(iterations):
        # Mỗi capsule con phân bổ tổng trọng số bằng 1 trên 65 lớp cha.
        couplings = logits.softmax(dim=-1)
        total = (couplings.unsqueeze(-1) * votes).sum(dim=1)
        output = squash(total, eps)
        if iteration < iterations - 1:
            # Tích vô hướng đo mức đồng thuận giữa vote và capsule cha.
            agreement = (votes * output.unsqueeze(1)).sum(dim=-1)
            logits = logits + agreement
    if return_couplings:
        return output, couplings
    return output


class DigitCaps(nn.Module):
    """Kiến trúc P03 cố định: 800 capsule 8 chiều thành 65 capsule 16 chiều.

    Mỗi cặp con/cha có ma trận biến đổi 8×16 riêng; khởi tạo chuẩn biên độ nhỏ.
    Module không lưu trạng thái routing giữa các lần forward.
    """

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(800, CLASS_COUNT, 8, 16))
        nn.init.normal_(self.weight, mean=0, std=0.01)

    def transform_votes(self, primary_capsules: Tensor) -> Tensor:
        """Nhân capsule con với ma trận từng lớp để tạo votes [N,800,65,16].

        Đầu vào [N,800,8]; trọng số được dùng chung theo chiều batch.
        """
        _check_float(primary_capsules)
        if primary_capsules.ndim != 3 or primary_capsules.shape[1:] != (800, 8):
            raise ValueError("PrimaryCaps must supply shape [N,800,8]")
        return torch.einsum("nid,ijdo->nijo", primary_capsules, self.weight)

    def forward(self, primary_capsules: Tensor) -> Tensor:
        return dynamic_routing(self.transform_votes(primary_capsules), iterations=3)


def capsule_lengths(capsules: Tensor) -> Tensor:
    """Lấy chuẩn L2 thành điểm lớp [N,65], đạo hàm hữu hạn tại vector không."""
    _check_float(capsules)
    if capsules.ndim != 3 or capsules.shape[1:] != (CLASS_COUNT, 16):
        raise ValueError("capsules must have shape [N,65,16]")
    return torch.linalg.vector_norm(capsules, dim=-1)


def decode_capsules(capsules: Tensor) -> list[list[int]]:
    """Chọn lớp có capsule dài nhất rồi giải mã bằng mapping 65 lớp chính thức."""
    class_ids = capsule_lengths(capsules).argmax(dim=-1).detach().cpu().tolist()
    return [decode_class_id(class_id) for class_id in class_ids]
