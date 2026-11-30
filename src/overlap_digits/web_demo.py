"""UI P06-C chạy local; mặc định chỉ dùng MOCK, không thực hiện inference."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from PIL import Image


MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PREVIEW_PIXELS = 16_000_000
MOCK_NOTICE = "MOCK — KẾT QUẢ GIẢ, không phải nhận dạng từ ảnh hoặc checkpoint."
SCOPE_NOTICE = (
    "Chỉ nhận dạng một hoặc hai chữ số; cặp không xét thứ tự và giữ số lặp. "
    "Ảnh từ ba chữ số trở lên ngoài phạm vi; không tự phát hiện/từ chối ảnh này."
)


class PredictionAdapter(Protocol):
    """Ranh giới UI đề xuất, chưa phải API P06-B đã chốt.

    Adapter thật phải gọi P06-B trên CPU với preprocessing/checkpoint/config
    đã kiểm chứng. Chỉ nhận đường dẫn ảnh, không nhận nhãn thật.
    """

    is_mock: bool

    def predict(self, image_path: Path) -> list[int]: ...


class MockAdapter:
    """Luôn trả cùng cặp minh họa, không đọc ảnh để suy luận."""

    is_mock = True

    def predict(self, image_path: Path) -> list[int]:
        return [3, 8]


@dataclass
class DemoController:
    """Mỗi lần gọi trả đủ ba vùng UI; lỗi không giữ preview/kết quả cũ."""

    adapter: PredictionAdapter

    def _read_preview(self, upload):
        if not isinstance(upload, (str, Path)) or not str(upload).strip():
            return None, None, "Vui lòng upload một ảnh trước."
        path = Path(upload)
        try:
            if path.stat().st_size > MAX_UPLOAD_BYTES:
                return None, None, "Ảnh vượt giới hạn upload 10 MiB."
            with Image.open(path) as image:
                if image.width * image.height > MAX_PREVIEW_PIXELS:
                    return None, None, "Ảnh vượt giới hạn preview 16 triệu pixel."
                image.verify()
            with Image.open(path) as image:
                image.load()
                preview = image.copy()
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            return None, None, "Không đọc được ảnh: file thiếu, hỏng hoặc định dạng không hỗ trợ."
        return path, preview, ""

    def preview(self, upload):
        _, image, error = self._read_preview(upload)
        return image, "", error or "Đã nhận ảnh. Nhấn Dự đoán để tiếp tục."

    def predict(self, upload):
        path, image, error = self._read_preview(upload)
        if error:
            return None, "", error
        try:
            labels = self.adapter.predict(path)
            if (not isinstance(labels, (list, tuple)) or len(labels) not in (1, 2)
                    or any(type(label) is not int or not 0 <= label <= 9 for label in labels)):
                raise ValueError("Adapter must return one or two integer digits")
            labels = sorted(labels)
        except Exception:
            # Biên UI: không lộ traceback/đường dẫn/credential từ adapter bên ngoài.
            return None, "", "Không thể dự đoán. Kiểm tra adapter và checkpoint/config của P06-B."
        result = str(labels)
        if self.adapter.is_mock:
            result = f"MOCK — KẾT QUẢ GIẢ: {result}"
        return image, result, MOCK_NOTICE if self.adapter.is_mock else "Đã nhận kết quả từ adapter P06-B."


def build_demo(adapter=None):
    """Tiêm adapter để nối P06-B sau này; CLI hiện chỉ khởi chạy MOCK."""
    import gradio as gr

    controller = DemoController(MockAdapter() if adapter is None else adapter)
    with gr.Blocks(title="Overlap Digits — Demo local", analytics_enabled=False) as demo:
        gr.Markdown("# Nhận dạng chữ số viết tay\n" + SCOPE_NOTICE)
        gr.Markdown("**" + (MOCK_NOTICE if controller.adapter.is_mock
                             else "Adapter P06-B trên CPU; cần evidence tích hợp riêng.") + "**")
        with gr.Row():
            with gr.Column():
                upload = gr.File(label="Upload ảnh (tối đa 10 MiB)",
                                 file_types=["image"], type="filepath")
                submit = gr.Button("Dự đoán", variant="primary")
                clear = gr.Button("Xóa ảnh và kết quả")
            with gr.Column():
                preview = gr.Image(label="Ảnh đầu vào — chỉ preview", interactive=False)
                prediction = gr.Textbox(label="Kết quả (MOCK ở bản hiện tại)", interactive=False)
                status = gr.Textbox(label="Trạng thái", interactive=False)
        outputs = [preview, prediction, status]
        upload.change(controller.preview, inputs=upload, outputs=outputs,
                      concurrency_id="demo", concurrency_limit=1)
        submit.click(controller.predict, inputs=upload, outputs=outputs,
                     concurrency_id="demo", concurrency_limit=1)
        clear.click(lambda: (None, None, "", "Đã xóa ảnh và kết quả."),
                    outputs=[upload, *outputs], concurrency_id="demo", concurrency_limit=1)
    return demo


def main():
    """Chỉ mở loopback; không tạo public share hoặc tự mở trình duyệt."""
    build_demo().launch(server_name="127.0.0.1", share=False,
                        inbrowser=False, max_file_size="10mb")


if __name__ == "__main__":
    main()
