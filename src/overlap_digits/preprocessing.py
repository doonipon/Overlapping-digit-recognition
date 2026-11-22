"""Tiền xử lý ảnh viết tay thật cho P06.

Quy ước đầu ra: Tensor float32 có shape [1, 36, 36], nền tối và nét sáng,
giá trị pixel trong [0, 1]. Kích thước 36 và vùng nội dung 28 bám theo
quy ước P01/P02; các tham số vẫn cần được chọn/kiểm chứng trên real-dev.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Union

import numpy as np
import torch
from PIL import Image, ImageOps


ImageInput = Union[str, Path, Image.Image, np.ndarray, torch.Tensor]


@dataclass(frozen=True)
class PreprocessingConfig:
    """Cấu hình preprocessing có thể lưu cùng checkpoint."""

    canvas_size: int = 36
    content_size: int = 28
    foreground_threshold: float = 0.08
    invert: str = "auto"

    def __post_init__(self) -> None:
        if type(self.canvas_size) is not int or self.canvas_size <= 0:
            raise ValueError("canvas_size phải là số nguyên dương")
        if type(self.content_size) is not int or not 0 < self.content_size <= self.canvas_size:
            raise ValueError("content_size phải nằm trong khoảng 1..canvas_size")
        if not np.isfinite(self.foreground_threshold) or not 0 < self.foreground_threshold < 1:
            raise ValueError("foreground_threshold phải nằm trong khoảng (0, 1)")
        if self.invert not in ("auto", "always", "never"):
            raise ValueError("invert chỉ nhận 'auto', 'always' hoặc 'never'")

    def to_dict(self) -> dict:
        """Trả về dict thuần để ghi vào metadata checkpoint."""
        return asdict(self)


DEFAULT_PREPROCESSING_CONFIG = PreprocessingConfig()


def _normalize_numeric_array(array: np.ndarray) -> np.ndarray:
    """Đưa ảnh số về float32 [0,1], không tự đoán các dải giá trị khác."""
    if array.size == 0:
        raise ValueError("ảnh đầu vào rỗng")
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError("ảnh đầu vào phải chứa dữ liệu số")
    values = np.asarray(array, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("ảnh chứa NaN hoặc infinity")
    minimum = float(values.min())
    maximum = float(values.max())
    if minimum < 0 or maximum > 255:
        raise ValueError("pixel phải nằm trong [0,1] hoặc [0,255]")
    if maximum > 1:
        values = values / 255.0
    return np.clip(values, 0.0, 1.0)


def _array_to_grayscale(image: np.ndarray) -> np.ndarray:
    """Nhận HxW, 1xHxW, HxWx3/4 hoặc 3/4xHxW và chuyển sang ảnh xám."""
    array = np.asarray(image)
    if array.ndim == 3 and array.shape[0] in (1, 3, 4) and array.shape[-1] not in (1, 3, 4):
        array = np.moveaxis(array, 0, -1)
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    if array.ndim == 2:
        return _normalize_numeric_array(array)
    if array.ndim != 3 or array.shape[-1] not in (3, 4):
        raise ValueError("ảnh phải có dạng HxW, HxWx3/4 hoặc 1/3/4xHxW")
    channels = _normalize_numeric_array(array)
    rgb = channels[..., :3]
    # Công thức độ sáng tiêu chuẩn, giữ lại nét xám thay vì nhị phân hóa.
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    if channels.shape[-1] == 4:
        alpha = channels[..., 3:4]
        # Ảnh trong suốt được ghép lên nền trắng để không biến nền thành nét đen.
        gray = gray * alpha[..., 0] + (1.0 - alpha[..., 0])
    return np.asarray(gray, dtype=np.float32)


def _load_grayscale(image: ImageInput) -> np.ndarray:
    """Đọc đường dẫn/PIL/NumPy/Tensor và trả về ảnh xám float32."""
    if isinstance(image, (str, Path)):
        path = Path(image)
        if not path.is_file():
            raise FileNotFoundError(f"không tìm thấy ảnh: {path}")
        with Image.open(path) as opened:
            pil_image = ImageOps.exif_transpose(opened)
            if pil_image.mode in ("RGBA", "LA") or "transparency" in pil_image.info:
                rgba = pil_image.convert("RGBA")
                background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                pil_image = Image.alpha_composite(background, rgba).convert("RGB")
            else:
                pil_image = pil_image.convert("RGB")
            return np.asarray(pil_image.convert("L"), dtype=np.float32) / 255.0

    if isinstance(image, Image.Image):
        pil_image = ImageOps.exif_transpose(image)
        if pil_image.mode in ("RGBA", "LA") or "transparency" in pil_image.info:
            rgba = pil_image.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            pil_image = Image.alpha_composite(background, rgba).convert("RGB")
        else:
            pil_image = pil_image.convert("RGB")
        return np.asarray(pil_image.convert("L"), dtype=np.float32) / 255.0

    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().numpy()
    return _array_to_grayscale(np.asarray(image))


def _should_invert(gray: np.ndarray, mode: str) -> bool:
    """Tự nhận biết nền sáng qua trung vị viền ảnh; có thể ép bằng cấu hình."""
    if mode == "always":
        return True
    if mode == "never":
        return False
    border = np.concatenate((gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]))
    return float(np.median(border)) >= 0.5


def preprocess_image(
    image: ImageInput,
    config: PreprocessingConfig = DEFAULT_PREPROCESSING_CONFIG,
) -> torch.Tensor:
    """Tiền xử lý một ảnh thật thành Tensor float32 [1, canvas_size, canvas_size].

    - Tự phát hiện nền sáng/tối (hoặc dùng config.invert để ép quy ước).
    - Tìm vùng nét bằng ngưỡng chỉ dùng để xác định bounding box.
    - Giữ ảnh xám liên tục, thu phóng bảo toàn tỷ lệ vào content_size.
    - Đặt giữa canvas nền đen để khớp quy ước ảnh P01/P02.
    """
    if not isinstance(config, PreprocessingConfig):
        raise TypeError("config phải là PreprocessingConfig")

    gray = _load_grayscale(image)
    if gray.ndim != 2 or min(gray.shape) < 1:
        raise ValueError("ảnh xám phải có chiều cao và chiều rộng dương")

    invert = _should_invert(gray, config.invert)
    normalized = 1.0 - gray if invert else gray

    # Ngưỡng chỉ dùng tìm vùng chữ số; pixel đầu ra vẫn giữ mức xám gốc.
    foreground = normalized > config.foreground_threshold
    rows, columns = np.where(foreground)
    if rows.size == 0:
        raise ValueError("không tìm thấy nét chữ số; ảnh có thể trống hoặc quá mờ")

    cropped = normalized[rows.min():rows.max() + 1, columns.min():columns.max() + 1]
    crop_height, crop_width = cropped.shape
    scale = min(config.content_size / crop_width, config.content_size / crop_height)
    new_width = max(1, min(config.content_size, int(round(crop_width * scale))))
    new_height = max(1, min(config.content_size, int(round(crop_height * scale))))

    # Pillow LANCZOS cho phép thu phóng ảnh xám mượt, không làm méo tỷ lệ.
    pixels = np.asarray(np.round(cropped * 255.0), dtype=np.uint8)
    resized_image = Image.fromarray(pixels, mode="L").resize(
        (new_width, new_height), resample=Image.Resampling.LANCZOS
    )
    resized = np.asarray(resized_image, dtype=np.float32) / 255.0

    canvas = np.zeros((config.canvas_size, config.canvas_size), dtype=np.float32)
    top = (config.canvas_size - new_height) // 2
    left = (config.canvas_size - new_width) // 2
    canvas[top:top + new_height, left:left + new_width] = resized

    # Thêm trục kênh; DataLoader/model sẽ thêm trục batch thành [N,1,H,W].
    return torch.from_numpy(canvas.copy()).unsqueeze(0).to(dtype=torch.float32)


def preprocessing_config_dict(
    config: PreprocessingConfig = DEFAULT_PREPROCESSING_CONFIG,
) -> dict:
    """Tiện ích lấy cấu hình JSON-serializable để lưu trong checkpoint."""
    return config.to_dict()
