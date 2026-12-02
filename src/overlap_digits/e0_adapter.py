"""Nối thử nghiệm E0 với P06-A global; không khẳng định tương đương preprocessing."""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path

from torch import Tensor

from .inference import (
    InferenceError, InferenceSession, MAPPING_VERSION, P04_PREPROCESSING,
)
from .models import CapsNet
from .training.checkpoint import load_model_for_inference

E0_SHA256 = "71b96182adb268eb5da52c9b8ac05494f2767a98e9efb4fe10c3a3c194c0a553"
E0_SOURCE = "832bdb0c6e29f13576785b2aececb5a56be081de"
E0_RUN_ID = "experiment-32500-val3250-test3250-wd-es-v1"
GLOBAL_CONFIG = {
    "canvas_size": 36, "content_size": 28, "foreground_threshold": 0.08,
    "invert": "auto", "background_method": "global",
    "background_noise_floor": 0.025,
}


def _sha256(path: Path) -> str:
    """Băm file chỉ đọc theo từng khối, không sửa checkpoint."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _global_config(values: dict):
    """Đối chiếu cấu hình đã duyệt rồi dùng đúng API cấu hình của P06-A."""
    if not isinstance(values, dict) or values != GLOBAL_CONFIG:
        raise InferenceError("Cần đầy đủ config P06-A global đã duyệt; không ghi đè metadata P04.")
    if any(type(values[key]) is not type(expected) for key, expected in GLOBAL_CONFIG.items()):
        raise InferenceError("Kiểu dữ liệu config global không đúng hợp đồng.")
    try:
        from .preprocessing import PreprocessingConfig
    except ImportError as error:
        raise InferenceError("Thiếu module P06-A chính thức overlap_digits.preprocessing.") from error
    config = PreprocessingConfig(**values)
    if config.to_dict() != GLOBAL_CONFIG:
        raise InferenceError("API P06-A không giữ đúng config global đã duyệt.")
    return config


class ExperimentalE0Session(InferenceSession):
    """Session bật riêng để thử chuyển miền; schema prediction giữ nguyên."""

    @classmethod
    def from_e0_checkpoint(
        cls, path: str | Path, *, preprocessing_config: dict
    ) -> "ExperimentalE0Session":
        """Kiểm độc lập checkpoint P04 và config P06-A, không tráo metadata.

        Hash khóa đúng binary E0 đã duyệt. Loader P04 vẫn nhận preprocessing
        huấn luyện P04; global chỉ áp dụng sau đó cho ảnh thật lúc inference.
        """
        try:
            config = _global_config(preprocessing_config)
            target = Path(path)
            if _sha256(target) != E0_SHA256:
                raise InferenceError("Sai SHA-256: chỉ chấp nhận best.pt E0 đã duyệt.")
            model = CapsNet()
            checked = load_model_for_inference(
                target, model=model, device="cpu",
                class_mapping_version=MAPPING_VERSION, input_size=[1, 36, 36],
                preprocessing=dict(P04_PREPROCESSING),
            )
            expected = {"epoch": 5, "code_commit": E0_SOURCE, "run_id": E0_RUN_ID}
            if any(checked[key] != value for key, value in expected.items()):
                raise InferenceError("Epoch/source/run_id không đúng checkpoint E0 đã duyệt.")
            if _sha256(target) != E0_SHA256:
                raise InferenceError("Checkpoint thay đổi trong khi nạp; từ chối session.")
            session = cls(model, run_id=checked["run_id"])
            session._real_config = config
            # Lưu hai phía riêng, không đưa config global vào checkpoint.
            session._experimental_provenance = {
                "experimental": True, "domain_shift": True,
                "checkpoint_sha256": E0_SHA256, **expected,
                "checkpoint_preprocessing": copy.deepcopy(checked["preprocessing"]),
                "inference_preprocessing": config.to_dict(),
                "quality_acceptance": False,
            }
            return session
        except InferenceError:
            raise
        except (OSError, ValueError, TypeError, RuntimeError, KeyError, EOFError) as error:
            raise InferenceError(f"Không tạo được adapter E0: {error}") from error

    @property
    def experimental_provenance(self) -> dict:
        """Trả bản sao provenance; caller không sửa được cấu hình session."""
        return copy.deepcopy(getattr(self, "_experimental_provenance", {}))

    def predict_real_image(self, image: object) -> dict:
        """Dùng preprocessing P06-A nguyên vẹn rồi gọi API tensor hiện có."""
        if not getattr(self, "_experimental_provenance", {}).get("experimental"):
            raise InferenceError("Phải tạo session bằng from_e0_checkpoint trước ảnh thật.")
        try:
            from .preprocessing import preprocess_image
            tensor = preprocess_image(image, self._real_config)
            if not isinstance(tensor, Tensor):
                raise InferenceError("P06-A phải trả torch.Tensor [1,36,36].")
            return self.predict_tensor(tensor.unsqueeze(0))
        except InferenceError:
            raise
        except (ImportError, OSError, ValueError, TypeError, RuntimeError) as error:
            raise InferenceError(f"Lỗi preprocessing P06-A: {error}") from error
