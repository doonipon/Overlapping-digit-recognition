"""Ghép Conv/PrimaryCaps và DigitCaps thành giao diện CapsNet 65 lớp.

Model trả vector capsule, không trả scores, nhãn hoặc loss. Bên gọi dùng
capsule_lengths/decode_capsules riêng; hợp đồng này tương thích engine P04.
"""

from torch import Tensor, nn

from .primary_caps import ConvPrimaryCaps
from .routing import DigitCaps


class CapsNet(nn.Module):
    """Nhận ảnh số thực [N,1,36,36], N>0; trả Tensor [N,65,16].

    Hai submodule được đăng ký để optimizer và state_dict thấy đủ tham số.
    Không resize, chuẩn hóa hoặc tự chuyển dtype/device của ảnh. Validation
    đầu vào và TypeError/ValueError được kế thừa trực tiếp từ ConvPrimaryCaps.
    Chỉ kiểm chứng pipeline đầy đủ với CPU float32, chưa cam kết mixed precision.
    """

    def __init__(self) -> None:
        """Khởi tạo hai khối đã thống nhất, giữ nguyên kiến trúc và trọng số mặc định."""
        super().__init__()
        self.primary_caps = ConvPrimaryCaps()
        self.digit_caps = DigitCaps()

    def forward(self, images: Tensor) -> Tensor:
        """Nối ảnh -> 800 capsule sơ cấp -> 65 capsule lớp, giữ luồng gradient.

        [N,1,36,36] -> [N,800,8] -> [N,65,16]. Bên trong DigitCaps,
        votes [N,800,65,16] được định tuyến ba vòng. Chỉ trả một Tensor để
        engine P04 có thể lấy độ dài capsule thành scores [N,65] đúng một lần.
        """
        primary_capsules = self.primary_caps(images)
        return self.digit_caps(primary_capsules)
