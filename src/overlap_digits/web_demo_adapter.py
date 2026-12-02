"""Cầu nối UI với P06-B; không cài lại preprocessing hoặc inference."""
from pathlib import Path


class DemoConfigurationError(ValueError):
    """Thông báo khởi động an toàn, không đưa đường dẫn/traceback lên UI."""


class DemoPredictionError(ValueError):
    """Lỗi request REAL đã được đổi thành thông báo dành cho người dùng."""


class E0GradioAdapter:
    """Nạp một session CPU rồi trả nhãn qua hợp đồng adapter của Gradio."""

    is_mock = False

    def __init__(self, session):
        self._session = session

    @classmethod
    def from_paths(cls, checkpoint: Path, real_config: Path):
        # Import chậm: chế độ MOCK không cần nạp PyTorch/checkpoint.
        from .e0_adapter import ExperimentalE0Session
        from .inference import InferenceError
        from .predict import _read_real_config

        try:
            config = _read_real_config(str(real_config))
        except (OSError, ValueError) as error:
            raise DemoConfigurationError(
                "Không đọc/xác minh được JSON global P06-A; dùng đúng file đã khóa."
            ) from error
        try:
            session = ExperimentalE0Session.from_e0_checkpoint(
                checkpoint, preprocessing_config=config)
        except (InferenceError, OSError, RuntimeError) as error:
            raise DemoConfigurationError(
                "Không nạp được checkpoint E0; kiểm tra file, SHA-256 và metadata đã khóa."
            ) from error
        return cls(session)

    @property
    def provenance(self):
        return self._session.experimental_provenance

    def predict(self, image_path: Path) -> list[int]:
        from .inference import predict_request

        response = predict_request(self._session, image_path, input_mode="real-image")
        if response["status"] != "ok":
            raise DemoPredictionError(
                "Không thể suy luận ảnh trên CPU. Kiểm tra ảnh có nét chữ số rõ và cấu hình REAL."
            )
        # Mapping và giải mã thuộc P06-B; UI chỉ nhận bản sao danh sách nhãn.
        return list(response["prediction"]["labels"])
