"""Tiền xử lý ảnh viết tay thật cho P06.

Quy ước đầu ra: Tensor float32 có shape [1, 36, 36], nền tối và nét sáng,
giá trị pixel trong [0, 1]. Kích thước 36 và vùng nội dung 28 bám theo
quy ước P01/P02; các tham số vẫn cần được chọn/kiểm chứng trên real-dev.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from numbers import Real
from pathlib import Path
from typing import Union

import numpy as np
import torch
from PIL import Image, ImageOps


ImageInput = Union[str, Path, Image.Image, np.ndarray, torch.Tensor]


@dataclass(frozen=True)
class PreprocessingConfig:
    """Cấu hình JSON cho tiền xử lý ảnh thật.

    foreground_threshold chọn pixel thuộc hộp bao sau khi chuẩn hóa.
    background_method chọn thuật toán: legacy giữ kết quả đã pin,
    global trừ mức nền tại viền, adaptive trừ nền ước lượng theo từng vùng,
    scan-v1 tạo ảnh scan trắng rồi lọc nhiễu biên trước bước tạo tensor.
    background_noise_floor là mức tương phản tối thiểu trên dải [0,1] để
    loại nhiễu nền trước khi chuẩn hóa; dùng cho các chế độ có sửa nền.
    """

    canvas_size: int = 36
    content_size: int = 28
    foreground_threshold: float = 0.08
    invert: str = "auto"
    background_method: str = "legacy"
    background_noise_floor: float = 0.025

    def __post_init__(self) -> None:
        """Kiểm tra kích thước, ngưỡng, polarity và chế độ nền trước khi dùng config."""
        if type(self.canvas_size) is not int or self.canvas_size <= 0:
            raise ValueError("canvas_size phải là số nguyên dương")
        if type(self.content_size) is not int or not 0 < self.content_size <= self.canvas_size:
            raise ValueError("content_size phải nằm trong khoảng 1..canvas_size")
        if (isinstance(self.foreground_threshold, bool)
                or not isinstance(self.foreground_threshold, Real)
                or not 0 < self.foreground_threshold < 1):
            raise ValueError("foreground_threshold phải nằm trong khoảng (0, 1)")
        if self.invert not in ("auto", "always", "never"):
            raise ValueError("invert chỉ nhận 'auto', 'always' hoặc 'never'")

        if self.background_method not in ("legacy", "global", "adaptive", "scan-v1"):
            raise ValueError("background_method chỉ nhận legacy, global, adaptive hoặc scan-v1")
        if (isinstance(self.background_noise_floor, bool)
                or not isinstance(self.background_noise_floor, Real)
                or not 0 < self.background_noise_floor < 1):
            raise ValueError("background_noise_floor phải nằm trong khoảng (0, 1)")
        if self.background_method == "legacy" and self.background_noise_floor != 0.025:
            raise ValueError("background_noise_floor không dùng cho legacy")

    def to_dict(self) -> dict:
        """Trả về cấu hình JSON; giữ nguyên các khóa của artifact legacy đã pin."""
        values = asdict(self)
        values["foreground_threshold"] = float(self.foreground_threshold)
        if self.background_method == "legacy":
            del values["background_method"]
            del values["background_noise_floor"]
        else:
            values["background_noise_floor"] = float(self.background_noise_floor)
        return values


DEFAULT_PREPROCESSING_CONFIG = PreprocessingConfig()


def _normalize_numeric_array(array: np.ndarray) -> np.ndarray:
    """Đưa ảnh số về float32 [0,1], không tự đoán các dải giá trị khác."""
    if array.size == 0:
        raise ValueError("ảnh đầu vào rỗng")
    integer = np.issubdtype(array.dtype, np.integer)
    if not integer and not np.issubdtype(array.dtype, np.floating):
        raise TypeError("ảnh đầu vào phải chứa số nguyên hoặc số thực")
    if not np.isfinite(array).all():
        raise ValueError("ảnh chứa NaN hoặc infinity")
    minimum, maximum = array.min(), array.max()
    if minimum < 0 or maximum > 255:
        raise ValueError("pixel phải nằm trong [0,1] hoặc [0,255]")
    values = array.astype(np.float32)
    return values / 255.0 if integer or maximum > 1 else values


def _array_to_grayscale(image: np.ndarray) -> np.ndarray:
    """Nhận H×W, H×W×C hoặc C×H×W với C là 1, 3 hoặc 4."""
    array = np.asarray(image)
    if array.ndim == 3:
        first = array.shape[0] in (1, 3, 4)
        last = array.shape[-1] in (1, 3, 4)
        if first and last:
            raise ValueError("shape ảnh nhập nhằng giữa HWC và CHW")
        if first:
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


def _pil_to_grayscale(image: Image.Image) -> np.ndarray:
    """Áp dụng hướng EXIF, ghép alpha lên trắng và trả ảnh xám float32 H×W trong [0,1]."""
    image = ImageOps.exif_transpose(image)
    if "A" in image.getbands() or "transparency" in image.info:
        rgba = image.convert("RGBA")
        white = Image.new("RGBA", rgba.size, "white")
        image = Image.alpha_composite(white, rgba)
    return np.asarray(image.convert("RGB").convert("L"), dtype=np.float32) / 255.0


def _load_grayscale(image: ImageInput) -> np.ndarray:
    """Đọc đường dẫn/PIL/NumPy/Tensor và trả về ảnh xám float32."""
    if isinstance(image, (str, Path)):
        path = Path(image)
        if not path.is_file():
            raise FileNotFoundError(f"không tìm thấy ảnh: {path}")
        with Image.open(path) as opened:
            return _pil_to_grayscale(opened)
    if isinstance(image, Image.Image):
        return _pil_to_grayscale(image)
    if isinstance(image, torch.Tensor):
        if image.layout != torch.strided or image.is_quantized:
            raise TypeError("Tensor ảnh phải có layout dense và không lượng tử hóa")
        image = image.detach().cpu()
        if image.dtype == torch.bfloat16:
            image = image.float()
        image = image.numpy()
    if not isinstance(image, np.ndarray):
        raise TypeError("ảnh phải là đường dẫn, PIL Image, NumPy array hoặc PyTorch Tensor")
    return _array_to_grayscale(image)


def _should_invert(gray: np.ndarray, mode: str) -> bool:
    """Tự nhận biết nền sáng qua trung vị viền ảnh; có thể ép bằng cấu hình."""
    if mode == "always":
        return True
    if mode == "never":
        return False
    border = np.concatenate((gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]))
    return float(np.median(border)) >= 0.5


def _border_pixels(gray: np.ndarray) -> np.ndarray:
    """Lấy mẫu bốn cạnh để ước lượng mức sáng đại diện của nền."""
    return np.concatenate((gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]))


def _correction_polarity(gray: np.ndarray, mode: str) -> bool:
    """Trả True nếu cần đảo ảnh xám để nét tối thành nét sáng.

    So sánh hai đuôi phân vị với trung vị viền. Phân vị hạn chế tác động
    của vài pixel lỗi và cho phép nhận diện giấy xám tối hơn mức 0,5.
    Khi hai phía có bằng chứng tương tự, giữ quy tắc polarity theo viền.
    """
    if mode != "auto":
        return mode == "always"
    border_level = float(np.median(_border_pixels(gray)))
    dark, light = np.percentile(gray, [1, 99])
    dark_contrast, light_contrast = border_level - dark, light - border_level
    if dark_contrast > 1.5 * light_contrast:
        return True
    if light_contrast > 1.5 * dark_contrast:
        return False
    return border_level >= 0.5


def _local_background(ink: np.ndarray) -> np.ndarray:
    """Ước lượng nền của ảnh đã đổi polarity, trả mảng cùng kích thước.

    Phép mở hình thái min rồi max bỏ các nét sáng hẹp hơn cửa sổ.
    Cửa sổ vuông tách được thành hai lượt một chiều. Chọn bán kính theo
    cạnh ngắn để theo được vùng bóng rộng trên ảnh mà vẫn loại nét mảnh.
    Lặp pixel ở biên để phép lọc không tự sinh đường viền tối.
    """
    radius = max(1, round(0.08 * min(ink.shape)))
    window_size = 2 * radius + 1
    background = ink
    for reduction in (np.min, np.max):
        for axis in (0, 1):
            padding = [(0, 0), (0, 0)]
            padding[axis] = (radius, radius)
            padded = np.pad(background, padding, mode="edge")
            windows = np.lib.stride_tricks.sliding_window_view(padded, window_size, axis=axis)
            background = reduction(windows, axis=-1)
    return background


def _background_contrast(gray: np.ndarray, config: PreprocessingConfig) -> np.ndarray:
    """Trả độ tương phản dương của nét so với nền, trước khi đổi thang mức xám.

    Giới hạn ảnh làm việc ở 512 pixel ở cạnh dài để giới hạn chi phí
    lọc CPU. BILINEAR giữ độ sáng liên tục khi giảm ảnh chụp lớn.
    """
    height, width = gray.shape
    if max(height, width) > 512:
        scale = 512 / max(height, width)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        gray = np.asarray(Image.fromarray(gray).resize(size, Image.Resampling.BILINEAR))

    ink = 1.0 - gray if _correction_polarity(gray, config.invert) else gray
    if config.background_method == "global":
        background = float(np.median(_border_pixels(ink)))
    else:
        background = _local_background(ink)

    # Sau phép trừ nền, độ tương phản dưới sàn nhiễu được đưa về 0.
    return np.maximum(ink - background - config.background_noise_floor, 0)


def _contrast_scale(contrast: np.ndarray, noise_floor: float) -> float:
    """Tính mức tham chiếu của nét dương và từ chối ảnh thiếu tương phản."""
    visible = contrast[contrast > 0]
    if visible.size == 0:
        raise ValueError("không tìm thấy nét có độ tương phản cao hơn nền")
    # Phân vị 95 giảm ảnh hưởng của outlier; chặn dưới bằng sàn nhiễu
    # để tránh khuếch đại lượng dư cực nhỏ khi ảnh gần như đồng nhất.
    return max(float(np.percentile(visible, 95)), noise_floor)


def _remove_background(gray: np.ndarray, config: PreprocessingConfig) -> np.ndarray:
    """Trả ảnh nét sáng đã trừ nền và chuẩn hóa về [0,1] cho global/adaptive."""
    contrast = _background_contrast(gray, config)
    return np.clip(contrast / _contrast_scale(contrast, config.background_noise_floor), 0, 1)


def _suppress_scan_border(ink: np.ndarray, threshold: float) -> np.ndarray:
    """Giảm vệt biên trong ảnh nét sáng float32 [0,1] trước khi lấy hộp bao.

    Chỉ xét thành phần 8-liên thông vượt ngưỡng và đi vào dải ngoài.
    Một vệt dài, mỏng, song song cạnh hoặc một vệt chéo sát góc có
    hình dạng khác nét chữ thông thường. Chỉ bỏ khi còn nét ở phần trong.
    """
    mask = ink > threshold
    height, width = ink.shape
    short_side = min(height, width)
    margin = max(1, round(short_side * 0.08))
    if not mask[margin:-margin, margin:-margin].any():
        return ink

    boundary = mask.copy()
    boundary[margin:-margin, margin:-margin] = False
    visited = np.zeros_like(mask)
    cleaned = ink.copy()
    for y, x in zip(*np.nonzero(boundary)):
        if visited[y, x]:
            continue
        component = [(int(y), int(x))]
        visited[y, x] = True
        # Duyệt cả thành phần để nét nối vào trong ảnh không bị cắt ở dải biên.
        for row, col in component:
            for near_y in range(max(0, row - 1), min(height, row + 2)):
                for near_x in range(max(0, col - 1), min(width, col + 2)):
                    if mask[near_y, near_x] and not visited[near_y, near_x]:
                        visited[near_y, near_x] = True
                        component.append((near_y, near_x))

        rows, cols = np.asarray(component).T
        top, bottom = int(rows.min()), int(rows.max())
        left, right = int(cols.min()), int(cols.max())
        box_height, box_width = bottom - top + 1, right - left + 1
        near_horizontal = min(bottom + 1, height - top) <= margin
        near_vertical = min(right + 1, width - left) <= margin
        horizontal_line = near_horizontal and box_width >= max(10 * box_height, 2 * margin)
        vertical_line = near_vertical and box_height >= max(10 * box_width, 2 * margin)
        corner = (near_horizontal and near_vertical and min(box_height, box_width) >= 3
                  and box_height <= 2 * box_width and box_width <= 2 * box_height
                  and len(component) < 0.55 * box_height * box_width)
        if horizontal_line or vertical_line or corner:
            cleaned[rows, cols] = 0
    return cleaned


def enhance_document_image(
    image: ImageInput, config: PreprocessingConfig | None = None,
) -> np.ndarray:
    """Đọc ảnh nguồn và trả ảnh scan xám float32 H×W, nền trắng, nét tối.

    Nhận cùng kiểu ảnh như preprocess_image. Mặc định dùng scan-v1.
    Config chỉ định polarity, sàn nhiễu và ngưỡng phát hiện nhiễu biên.
    Cạnh dài tối đa 512 pixel, giữ tỷ lệ và chưa crop về canvas CapsNet.
    Ảnh trống hoặc không đủ tương phản gây ValueError.
    """
    if config is None:
        config = PreprocessingConfig(background_method="scan-v1")
    if not isinstance(config, PreprocessingConfig):
        raise TypeError("config phải là PreprocessingConfig")
    if config.background_method != "scan-v1":
        raise ValueError("enhance_document_image cần background_method=scan-v1")
    gray = _load_grayscale(image)
    if gray.ndim != 2 or min(gray.shape) < 1 or gray.min() == gray.max():
        raise ValueError("không tìm thấy nét chữ số trong ảnh scan")
    contrast = _background_contrast(gray, config)
    initial_scale = _contrast_scale(contrast, config.background_noise_floor)
    # Đưa ngưỡng hộp bao về thang tương phản thô để đánh dấu vệt biên.
    # Tính lại thang sau lọc để vệt đậm không làm nét chữ thật tối yếu đi.
    cleaned = _suppress_scan_border(contrast, config.foreground_threshold * initial_scale)
    scale = _contrast_scale(cleaned, config.background_noise_floor)
    # Ảnh scan dùng độ sáng 1 ở nền. Đảo 1 - ink vẫn giữ độ xám của nét.
    return 1.0 - np.clip(cleaned / scale, 0, 1)


def preprocess_scanned_image(scan: np.ndarray, config: PreprocessingConfig) -> torch.Tensor:
    """Đưa ảnh scan float H×W trong [0,1] vào tensor [1,H,W] theo canvas.

    Scan đã có nền trắng và nét tối. Chỉ đảo, crop, resize và padding.
    Kiểm tra dữ liệu ở API này để ảnh đầu vào sai không bị lượng tử hóa ngầm.
    """
    if not isinstance(config, PreprocessingConfig):
        raise TypeError("config phải là PreprocessingConfig")
    if (not isinstance(scan, np.ndarray) or scan.ndim != 2 or not scan.size
            or not np.issubdtype(scan.dtype, np.floating)
            or not np.isfinite(scan).all() or scan.min() < 0 or scan.max() > 1):
        raise ValueError("ảnh scan phải là mảng xám kiểu số thực H×W trong [0,1]")
    return _format_model_tensor(1.0 - scan.astype(np.float32, copy=False), config)


def preprocess_image(
    image: ImageInput,
    config: PreprocessingConfig = DEFAULT_PREPROCESSING_CONFIG,
) -> torch.Tensor:
    """Tiền xử lý một ảnh thật thành Tensor float32 [1, canvas_size, canvas_size].

    - Tự phát hiện nền sáng/tối (hoặc dùng config.invert để ép quy ước).
    - Loại nền và chuẩn hóa tương phản nếu config chọn global hoặc adaptive.
    - Dùng ngưỡng để lấy một hộp bao toàn bộ nét của cả hai chữ số.
    - Giữ ảnh xám liên tục, thu phóng bảo toàn tỷ lệ vào content_size.
    - Đặt giữa canvas nền đen để khớp quy ước ảnh P01/P02.
    """
    if not isinstance(config, PreprocessingConfig):
        raise TypeError("config phải là PreprocessingConfig")

    if config.background_method == "scan-v1":
        scan = enhance_document_image(image, config)
        return preprocess_scanned_image(scan, config)

    gray = _load_grayscale(image)
    if gray.ndim != 2 or min(gray.shape) < 1:
        raise ValueError("ảnh xám phải có chiều cao và chiều rộng dương")

    if gray.min() == gray.max():
        raise ValueError("không tìm thấy nét chữ số; ảnh có màu đồng nhất")
    if config.background_method == "legacy":
        invert = _should_invert(gray, config.invert)
        normalized = 1.0 - gray if invert else gray
    else:
        normalized = _remove_background(gray, config)

    return _format_model_tensor(normalized, config)


def _format_model_tensor(normalized: np.ndarray, config: PreprocessingConfig) -> torch.Tensor:
    """Nhận ảnh nét sáng [0,1], trả tensor float32 [1,canvas_size,canvas_size]."""
    # Dùng mọi điểm vượt ngưỡng để khoanh vùng, kể cả khi hai chữ số rời nhau.
    # Crop lấy mức xám liên tục để giữ các nét mờ nằm trong hộp bao.
    foreground = normalized > config.foreground_threshold
    rows, columns = np.where(foreground)
    if rows.size == 0:
        raise ValueError("không tìm thấy nét chữ số; ảnh có thể trống hoặc quá mờ")

    cropped = normalized[rows.min():rows.max() + 1, columns.min():columns.max() + 1]
    crop_height, crop_width = cropped.shape
    # Cùng một hệ số cho hai chiều để vừa vùng nội dung và giữ tỷ lệ.
    scale = min(config.content_size / crop_width, config.content_size / crop_height)
    new_width = max(1, min(config.content_size, int(round(crop_width * scale))))
    new_height = max(1, min(config.content_size, int(round(crop_height * scale))))

    # Pillow LANCZOS cho phép thu phóng ảnh xám mượt, không làm méo tỷ lệ.
    pixels = np.asarray(np.round(cropped * 255.0), dtype=np.uint8)
    resized_image = Image.fromarray(pixels).resize(
        (new_width, new_height), resample=Image.Resampling.LANCZOS
    )
    resized = np.asarray(resized_image, dtype=np.float32) / 255.0

    canvas = np.zeros((config.canvas_size, config.canvas_size), dtype=np.float32)
    # Chia khoảng trống cho hai phía, chênh tối đa một pixel nếu kích thước lẻ.
    top = (config.canvas_size - new_height) // 2
    left = (config.canvas_size - new_width) // 2
    canvas[top:top + new_height, left:left + new_width] = resized

    # Thêm trục kênh; DataLoader/model sẽ thêm trục batch thành [N,1,H,W].
    return torch.from_numpy(canvas.copy()).unsqueeze(0).to(dtype=torch.float32)


def preprocessing_config_dict(
    config: PreprocessingConfig = DEFAULT_PREPROCESSING_CONFIG,
) -> dict:
    """Tiện ích lấy cấu hình JSON-serializable để lưu cùng dữ liệu ảnh thật."""
    return config.to_dict()
