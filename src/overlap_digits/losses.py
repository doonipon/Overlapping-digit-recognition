"""Margin Loss P04 trên độ dài 65 capsule, độc lập với vòng train/validation."""

import math
from numbers import Real

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from overlap_digits.labels import CLASS_COUNT


class MarginLoss(nn.Module):
    """Tổng margin loss theo lớp rồi lấy trung bình theo batch.

    Nhận scores [N,65] đã tính norm và class_ids [N], không dùng Softmax.
    FP16/BF16 tính loss bằng FP32 để giảm sai số khi cộng 65 lớp; gradient
    vẫn truyền về scores. FP32/FP64 giữ nguyên dtype, mọi phép tính giữ device.
    """

    def __init__(self, m_plus: float = 0.9, m_minus: float = 0.1,
                 lambda_: float = 0.5) -> None:
        super().__init__()
        for name, value in (("m_plus", m_plus), ("m_minus", m_minus), ("lambda_", lambda_)):
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{name} must be a real number")
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if not 0 <= m_minus < m_plus:
            raise ValueError("margins must satisfy 0 <= m_minus < m_plus")
        if lambda_ < 0:
            raise ValueError("lambda_ must be nonnegative")
        self.m_plus = float(m_plus)
        self.m_minus = float(m_minus)
        self.lambda_ = float(lambda_)

    def forward(self, scores: Tensor, class_ids: Tensor) -> Tensor:
        """Tính scalar loss; từ chối batch rỗng và đầu vào sai hợp đồng."""
        if not isinstance(scores, Tensor) or not scores.is_floating_point():
            raise TypeError("scores must be a floating point torch.Tensor")
        if scores.ndim != 2 or scores.shape[1] != CLASS_COUNT or scores.shape[0] == 0:
            raise ValueError("scores must have shape [N,65] with N > 0")
        if not torch.isfinite(scores).all():
            raise ValueError("scores must be finite")
        if (scores < 0).any():
            raise ValueError("scores must be nonnegative capsule lengths")
        integer_dtypes = tuple(getattr(torch, name) for name in (
            "uint8", "uint16", "uint32", "uint64", "int8", "int16", "int32", "int64"
        ) if hasattr(torch, name))
        if not isinstance(class_ids, Tensor) or class_ids.dtype not in integer_dtypes:
            raise TypeError("class_ids must be an integer torch.Tensor (not bool)")
        if class_ids.ndim != 1 or class_ids.shape[0] != scores.shape[0]:
            raise ValueError("class_ids must have shape [N] matching scores")
        if class_ids.device != scores.device:
            raise ValueError("scores and class_ids must be on the same device")
        indices = class_ids.to(dtype=torch.int64)
        if ((indices < 0) | (indices >= CLASS_COUNT)).any():
            raise ValueError("class_ids must be in [0,64]")

        work_scores = scores.float() if scores.dtype in (torch.float16, torch.bfloat16) else scores
        targets = F.one_hot(indices, num_classes=CLASS_COUNT)
        targets = targets.to(dtype=work_scores.dtype)
        positive = F.relu(self.m_plus - work_scores).square()
        negative = F.relu(work_scores - self.m_minus).square()
        per_class = targets * positive + self.lambda_ * (1 - targets) * negative
        return per_class.sum(dim=1).mean()
