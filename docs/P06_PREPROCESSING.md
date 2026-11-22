# P06-A — Tiền xử lý ảnh thật

## Phạm vi

Tài liệu này mô tả phần Quỳnh Anh phụ trách trong P06: chuẩn bị ảnh thật thành Tensor đầu vào cho mô hình. Module hiện **không dự đoán chữ số** và không cần P03/P04 để chạy kiểm thử.

## Hợp đồng đầu vào/đầu ra

- Đầu vào: đường dẫn ảnh, ảnh PIL, NumPy array hoặc PyTorch Tensor.
- Hỗ trợ ảnh xám, RGB/RGBA; dữ liệu số ở dải `[0,1]` hoặc `[0,255]`.
- Đầu ra mỗi ảnh: PyTorch `float32`, shape `[1,36,36]`, pixel trong `[0,1]`.
- Khi ghép batch: shape `[N,1,36,36]`.
- Quy ước mục tiêu hiện tại: nền tối, nét sáng; giữ mức xám liên tục, không nhị phân hóa ảnh.
- Giữ tỷ lệ ảnh, cắt vùng nét theo ngưỡng, thu phóng vào vùng tối đa `28×28`, rồi căn giữa trên canvas `36×36`.

## Cách dùng

```python
from overlap_digits.preprocessing import (
    PreprocessingConfig,
    preprocess_image,
)

config = PreprocessingConfig()
image_tensor = preprocess_image("path/to/handwritten.png", config)

# Nếu cần batch cho model:
batch = image_tensor.unsqueeze(0)  # [1, 1, 36, 36]
```

## Cấu hình

`PreprocessingConfig` có thể chuyển thành dict để lưu cùng metadata checkpoint:

- `canvas_size=36`
- `content_size=28`
- `foreground_threshold=0.08`
- `invert="auto"`

Không được xem các giá trị này là cấu hình cuối cùng cho ảnh thật. Nhóm phải chọn/kiểm tra ngưỡng, quy tắc đảo màu và kích thước vùng nội dung trên tập **real-dev**, sau đó khóa cấu hình trước khi đánh giá real-test. Khi tích hợp P04, cấu hình thực tế phải được lưu trong checkpoint và dùng lại nguyên trạng lúc predict.

## Giới hạn và việc cần phối hợp

1. Tự phát hiện nền hiện dùng trung vị vùng viền ảnh; ảnh có nền phức tạp, bóng, khung hoặc chữ sát mép cần kiểm tra thủ công.
2. Ngưỡng foreground chỉ dùng tìm bounding box, không xóa các mức xám bên trong vùng chữ.
3. Ảnh trắng trơn/đen trơn hoặc không tìm thấy nét vượt ngưỡng sẽ báo lỗi.
4. Ảnh trong suốt được ghép lên nền trắng trước khi chuyển grayscale.
5. Module không phát hiện đáng tin cậy ảnh có ba chữ số trở lên; phạm vi dự án là một hoặc hai chữ số.
6. Chưa có ảnh thật được nhóm gắn nhãn và kiểm tra chéo trong PR này; unit tests hiện dùng ảnh tổng hợp.
7. Trước khi tích hợp với P03/P04, cần xác nhận quy ước pixel đầu vào model và trường `preprocessing` trong checkpoint. Không tự ý sửa pipeline generator P02.

## Kiểm thử

Chạy từ thư mục gốc repository:

```powershell
$env:PYTHONPATH = "$PWD\src"
python -m unittest discover -s tests -p "test_preprocessing.py" -v
```

Các test bao phủ ảnh grayscale/RGB/RGBA, PIL, NumPy, Tensor, đường dẫn, nền sáng/tối, kích thước đầu ra, cấu hình, pixel lỗi và ảnh trống.
