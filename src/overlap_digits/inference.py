"""Suy luận CPU cho một tensor/PNG đã chuẩn hóa theo P04.

Chưa tích hợp biến đổi ảnh thật P06-A; không coi điểm capsule là xác suất.
"""
from __future__ import annotations

import json
from pathlib import Path
from pickle import UnpicklingError

import numpy as np
from PIL import Image, UnidentifiedImageError
import torch
from torch import Tensor

from .labels import decode_class_id
from .models import CapsNet, capsule_lengths
from .training.checkpoint import load_model_for_inference

MAPPING_VERSION = "62a73751767c026b6b163226072d9e9fa7381a13"
P04_PREPROCESSING = {"version": "p04-png-v1", "scale": "uint8/255"}


class InferenceError(ValueError):
    """Báo lỗi đầu vào/checkpoint có thể trình bày trực tiếp cho người dùng."""


def read_p04_png(path: str | Path) -> Tensor:
    """Đọc PNG xám L 36×36 có sẵn thành float32 CPU [1,1,36,36].

    Không đảo màu, crop, resize, pad hoặc tự chuyển ảnh RGB thành xám.
    Người gọi chịu trách nhiệm ảnh đã theo quy ước nền tối, nét sáng P04.
    """
    try:
        with Image.open(path) as image:
            if image.format != "PNG" or image.mode != "L" or image.size != (36, 36):
                raise InferenceError("Cần PNG xám L 36×36 đã chuẩn hóa theo P04.")
            if getattr(image, "n_frames", 1) != 1:
                raise InferenceError("Không hỗ trợ PNG nhiều frame.")
            if image.getexif().get(274, 1) != 1:
                raise InferenceError("Ảnh có EXIF xoay; cần PNG đã định hướng đúng.")
            pixels = np.array(image, dtype=np.float32) / 255.0
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as error:
        raise InferenceError(f"Không đọc được ảnh PNG: {path}") from error
    tensor = torch.from_numpy(pixels).unsqueeze(0).unsqueeze(0)
    _validate_tensor(tensor)
    return tensor


def _validate_tensor(image: Tensor) -> None:
    """Kiểm tra tensor một ảnh, không tự đổi dtype, device hoặc pixel."""
    if not isinstance(image, Tensor):
        raise InferenceError("Đầu vào phải là torch.Tensor.")
    if image.shape != (1, 1, 36, 36):
        raise InferenceError("Tensor phải có shape [1,1,36,36].")
    if image.dtype != torch.float32 or image.device.type != "cpu":
        raise InferenceError("Tensor phải là float32 trên CPU.")
    if not torch.isfinite(image).all() or image.min() < 0 or image.max() > 1:
        raise InferenceError("Pixel phải hữu hạn trong [0,1].")
    if image.min() == image.max():
        raise InferenceError("Ảnh đồng màu/trống không có nét để suy luận.")


class InferenceSession:
    """Giữ CapsNet đã nạp một lần để CLI/P06-C gọi lại trên CPU.

    Dùng from_checkpoint để khởi tạo từ checkpoint tin cậy. Constructor với
    model dùng cho kiểm thử/tích hợp tensor; không tự chứng minh model đã train.
    """

    def __init__(self, model: torch.nn.Module, *, run_id: str = "") -> None:
        """Đặt model về CPU float32/eval, không tạo optimizer hoặc training."""
        self.model = model.to(device="cpu", dtype=torch.float32).eval()
        self.run_id = run_id

    @classmethod
    def from_checkpoint(
        cls, path: str | Path, *, config_path: str | Path | None = None
    ) -> "InferenceSession":
        """Tái dùng loader P04 weights_only, metadata và strict state_dict.

        config_path tùy chọn chứa đúng object checkpoint['config'], không phải
        config preprocessing ảnh thật và không dùng để ghi đè metadata.
        """
        try:
            expected_config = None
            if config_path is not None:
                expected_config = json.loads(Path(config_path).read_text(encoding="utf-8"))
                if not isinstance(expected_config, dict):
                    raise InferenceError("Config đối chiếu phải là một JSON object.")
            model = CapsNet()
            checked = load_model_for_inference(
                path, model=model, device="cpu",
                class_mapping_version=MAPPING_VERSION,
                input_size=[1, 36, 36], preprocessing=dict(P04_PREPROCESSING),
            )
            if expected_config is not None and checked["config"] != expected_config:
                raise InferenceError("Config không khớp checkpoint; không được ghi đè.")
            return cls(model, run_id=checked["run_id"])
        except (OSError, ValueError, TypeError, RuntimeError, EOFError,
                UnpicklingError, KeyError, IndexError, OverflowError) as error:
            raise InferenceError(f"Không nạp được checkpoint/config: {error}") from error

    def predict_tensor(self, image: Tensor) -> dict:
        """Trả class_id, labels list[int], 65 scores và run_id cho một ảnh.

        Điểm là độ dài capsule chưa hiệu chuẩn; không phải confidence %.
        Argmax hòa chọn class ID nhỏ nhất theo quy tắc torch.argmax.
        """
        _validate_tensor(image)
        # eval kiểm soát dropout/buffers; inference_mode tắt tạo đồ thị gradient.
        self.model.eval()
        with torch.inference_mode():
            capsules = self.model(image)
            if (not isinstance(capsules, Tensor) or capsules.shape != (1, 65, 16)
                    or capsules.dtype != torch.float32 or capsules.device.type != "cpu"
                    or not torch.isfinite(capsules).all()):
                raise InferenceError("Model phải trả float32 CPU hữu hạn [1,65,16].")
            scores = capsule_lengths(capsules)
            if not torch.isfinite(scores).all():
                raise InferenceError("Điểm capsule không hữu hạn.")
            class_id = int(scores.argmax(dim=-1).item())
            values = scores[0].tolist()
        return {"class_id": class_id, "labels": decode_class_id(class_id),
                "capsule_score": values[class_id], "scores": values, "run_id": self.run_id}

    def predict_png(self, path: str | Path) -> dict:
        """Đọc PNG chuẩn P04 rồi gọi cùng API tensor; không xử lý ảnh thật."""
        return self.predict_tensor(read_p04_png(path))


def predict_request(
    session: InferenceSession | None, image: object, *, input_mode: str
) -> dict:
    """Trả envelope cho P06-C, không lưu prediction cũ khi lỗi.

    p04-png nhận str/Path, tensor nhận tensor chuẩn P04. real-image chặn
    trước I/O và model vì chưa chốt compatibility ngữ nghĩa với checkpoint.
    """
    if input_mode == "real-image":
        # Chỉ session E0 đã bật riêng mới chạy chuyển miền; luồng cũ vẫn chặn.
        from .e0_adapter import ExperimentalE0Session
        if isinstance(session, ExperimentalE0Session):
            try:
                result = session.predict_real_image(image)
                return {"status": "ok", "prediction": result, "error": None}
            except (InferenceError, OSError, RuntimeError, TypeError, ValueError) as error:
                return {"status": "error", "prediction": None,
                        "error": {"code": "inference_failed", "message": str(error)}}
        return {"status": "blocked", "prediction": None, "error": {
            "code": "preprocessing_compatibility",
            "message": (
                "BLOCKED: real-v2 đã khóa nhưng chưa được xác nhận tương thích "
                "ngữ nghĩa với checkpoint p04-png-v1. Cần nhóm trưởng chốt "
                "hợp đồng P04–P06 trước inference ảnh thật."
            )}}
    if input_mode not in ("p04-png", "tensor"):
        return {"status": "error", "prediction": None, "error": {
            "code": "invalid_input_mode",
            "message": "input_mode phải là p04-png, tensor hoặc real-image."}}
    try:
        if not isinstance(session, InferenceSession):
            raise InferenceError("Cần InferenceSession đã nạp checkpoint hợp lệ.")
        if input_mode == "p04-png":
            if not isinstance(image, (str, Path)):
                raise InferenceError("Chế độ p04-png chỉ nhận đường dẫn str/Path.")
            result = session.predict_png(image)
        else:
            result = session.predict_tensor(image)
        return {"status": "ok", "prediction": result, "error": None}
    except (InferenceError, OSError, RuntimeError, TypeError, ValueError) as error:
        return {"status": "error", "prediction": None,
                "error": {"code": "inference_failed", "message": str(error)}}
