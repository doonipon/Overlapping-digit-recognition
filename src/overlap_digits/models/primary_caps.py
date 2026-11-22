"""Trích xuất capsule sơ cấp từ ảnh xám [N,1,36,36] thành [N,800,8].

Module chỉ thực hiện hai convolution, nhóm vector và squash; không phân loại.
Đầu ra dành cho DigitCaps của P03. Hiện chỉ kiểm chứng CPU float32;
chưa cam kết mixed precision hoặc ổn định với giá trị cực lớn.
"""

import math

import torch
from torch import Tensor, nn


def _squash(vectors: Tensor, eps: float = 1e-8) -> Tensor:
    """Co độ dài vector theo chiều cuối, giữ shape và hướng vector khác không.

    Nhận tensor số thực [...,D] và epsilon dương, hữu hạn. Công thức là
    ||s||²/(1+||s||²) × s/sqrt(||s||²+eps). Epsilon bảo vệ mẫu số tại zero,
    nhờ đó vector zero vẫn cho output zero và gradient hữu hạn ở float32.
    Báo TypeError nếu sai kiểu tensor/epsilon; ValueError nếu epsilon sai miền.

    Đây là implementation nội bộ tạm thời để kiểm thử độc lập khi PR #21
    chưa merge. Khi tích hợp, nhóm cần thống nhất một squash chung với
    Routing/DigitCaps, không duy trì lâu dài hai implementation trùng nhau.
    """
    if not isinstance(vectors, Tensor) or not vectors.is_floating_point():
        raise TypeError("vectors must be a floating point torch.Tensor")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise TypeError("eps must be a real number")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be positive and finite")
    squared_norm = vectors.square().sum(dim=-1, keepdim=True)
    return squared_norm / (1 + squared_norm) * vectors / torch.sqrt(squared_norm + eps)


def _group_capsules(feature_map: Tensor) -> Tensor:
    """Nhóm feature map nội bộ [N,64,10,10] thành [N,800,8] trước squash.

    Bên gọi phải cung cấp feature map đúng shape từ Conv2. Thứ tự capsule:
    hàng h, cột w, nhóm g; i=(h*10+w)*8+g. Thành phần d lấy từ channel g*8+d.
    Reshape/permute giữ luồng gradient, không trộn các ảnh trong batch.
    """
    batch_size = feature_map.shape[0]
    # Tách 64 channel thành 8 nhóm, mỗi nhóm là vector có 8 thành phần:
    # [N,C,H,W] -> [N,G,D,H,W], với G=D=8 và H=W=10.
    grouped = feature_map.reshape(batch_size, 8, 8, 10, 10)
    # Đưa vị trí không gian lên trước nhóm để thứ tự là hàng -> cột -> nhóm.
    # [N,G,D,H,W] -> [N,H,W,G,D] -> [N,10*10*8,8].
    return grouped.permute(0, 3, 4, 1, 2).reshape(batch_size, 800, 8)


class ConvPrimaryCaps(nn.Module):
    """Hai convolution tạo 800 capsule, mỗi capsule là vector đặc trưng 8 chiều.

    Nhận ảnh số thực [N,1,36,36], N>0; trả [N,800,8] sau squash.
    Capsule mô tả đặc trưng học được, chưa phải nhãn hay xác suất chữ số.
    Model và input phải cùng dtype/device theo quy tắc PyTorch; module không
    tự chuyển đổi, resize hoặc chuẩn hóa. Không cố định kích thước batch.
    """

    def __init__(self) -> None:
        """Đăng ký Conv1/Conv2 với khởi tạo mặc định của nn.Conv2d."""
        super().__init__()
        # in_channels/out_channels là số kênh vào/ra. Kernel 9x9 quét với
        # stride là bước dịch; padding=0 nghĩa là không thêm viền ảnh.
        # Kích thước ra: floor((L+2*padding-kernel)/stride)+1.
        # Conv1: (36-9)/1+1=28; Conv2: floor((28-9)/2)+1=10.
        self.conv1 = nn.Conv2d(1, 64, kernel_size=9, stride=1, padding=0)
        self.conv2 = nn.Conv2d(64, 64, kernel_size=9, stride=2, padding=0)

    def forward(self, images: Tensor) -> Tensor:
        """Chuyển ảnh hợp lệ thành capsule và giữ gradient qua cả hai Conv.

        Báo TypeError nếu không phải tensor số thực; ValueError nếu sai shape
        hoặc batch rỗng. Input sai bị từ chối, không tự sửa dữ liệu đầu vào.
        """
        if not isinstance(images, Tensor) or not images.is_floating_point():
            raise TypeError("images must be a floating point torch.Tensor")
        if images.ndim != 4 or images.shape[1:] != (1, 36, 36) or images.shape[0] <= 0:
            raise ValueError("images must have shape [N,1,36,36] with N > 0")
        # Chỉ Conv1 có ReLU: [N,1,36,36] -> [N,64,28,28].
        features = torch.relu(self.conv1(images))
        # Conv2 giữ cả thành phần âm để vector capsule biểu diễn được hướng.
        # [N,64,28,28] -> [N,64,10,10] -> [N,800,8].
        features = self.conv2(features)
        return _squash(_group_capsules(features))
