"""UI P06-C local: MOCK mặc định hoặc REAL CPU E0 được bật rõ ràng."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from PIL import Image

from .web_demo_adapter import DemoConfigurationError, DemoPredictionError, E0GradioAdapter


MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PREVIEW_PIXELS = 16_000_000
DEMO_CSS = Path(__file__).with_name("web_demo.css").read_text(encoding="utf-8")
MOCK_NOTICE = "MOCK — KẾT QUẢ GIẢ, không phải nhận dạng từ ảnh hoặc checkpoint."
REAL_NOTICE = (
    "REAL CPU — E0 thử nghiệm + P06-A global. Có domain shift; "
    "chưa nghiệm thu chất lượng nhận dạng. Điểm capsule không phải confidence."
)
SCOPE_NOTICE = (
    "Chỉ nhận dạng một hoặc hai chữ số; cặp không xét thứ tự và giữ số lặp. "
    "Ảnh từ ba chữ số trở lên ngoài phạm vi; không tự phát hiện/từ chối ảnh này."
)


class PredictionAdapter(Protocol):
    """Ranh giới UI; adapter REAL gọi envelope P06-B bên trong.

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
        except DemoPredictionError as error:
            return None, "", str(error)
        except Exception:
            # Biên UI: không lộ traceback/đường dẫn/credential từ adapter bên ngoài.
            return None, "", "Không thể dự đoán. Kiểm tra adapter và checkpoint/config của P06-B."
        result = str(labels)
        if self.adapter.is_mock:
            result = f"MOCK — KẾT QUẢ GIẢ: {result}"
        return image, result, MOCK_NOTICE if self.adapter.is_mock else REAL_NOTICE


def build_demo(adapter=None):
    """Adapter được tạo trước khi phục vụ; không nạp checkpoint mỗi request."""
    import gradio as gr

    controller = DemoController(MockAdapter() if adapter is None else adapter)
    with gr.Blocks(title="Overlap Digits — Demo local", analytics_enabled=False, fill_width=True) as demo:
        gr.HTML(
            '<div class="hero"><div class="eyebrow">OVERLAP DIGITS / LOCAL DEMO</div>'
            '<h1>Nhận dạng <span>chữ số viết tay</span></h1>'
            '<p>Một ảnh đầu vào. Một hoặc hai chữ số. Khám phá giao diện demo.</p></div>'
        )
        gr.Markdown("**" + (MOCK_NOTICE if controller.adapter.is_mock
                             else REAL_NOTICE) + "**",
                    elem_id="mode-notice")
        with gr.Row(elem_id="demo-columns"):
            with gr.Column(elem_id="input-card", elem_classes=["demo-card"], min_width=300):
                gr.Markdown("### 01 · Ảnh đầu vào\nUpload ảnh để xem trước", elem_classes=["card-heading"])
                upload = gr.File(label="Upload ảnh (tối đa 10 MiB)",
                                 file_types=["image"], type="filepath", elem_id="image-upload", interactive=True)
                preview = gr.Image(label="Ảnh đầu vào — chỉ preview", interactive=False,
                                   height=230, elem_id="image-preview")
                submit = gr.Button("Dự đoán", variant="primary", elem_id="predict-button", interactive=False)
                clear = gr.Button("Xóa ảnh và kết quả", elem_id="clear-button")
            with gr.Column(elem_id="result-card", elem_classes=["demo-card"], min_width=300):
                gr.Markdown("### 02 · Kết quả\nNhãn dự đoán sẽ được hiển thị tại đây",
                            elem_classes=["card-heading"])
                prediction = gr.Textbox(label="Kết quả (MOCK)" if controller.adapter.is_mock else "Kết quả (REAL CPU)", interactive=False,
                                        placeholder="Chưa có kết quả", lines=3, elem_id="prediction-result")
                status = gr.Textbox(label="Trạng thái", interactive=False,
                                    placeholder="Sẵn sàng nhận ảnh", lines=3, elem_id="demo-status")
                gr.HTML('<div class="label-guide"><span>01 / Đơn</span><b>[3]</b>'
                        '<span>02 / Đôi khác nhãn</span><b>[3, 8]</b>'
                        '<span>02 / Đôi cùng nhãn</span><b>[3, 3]</b></div>')
                gr.Markdown(SCOPE_NOTICE, elem_id="scope-notice")
        gr.Markdown("P06-C · Python + Gradio · Chạy local · " +
                    ("MOCK: kết quả giả, không inference thật" if controller.adapter.is_mock
                     else "REAL CPU: E0 thử nghiệm, không confidence đã hiệu chuẩn"),
                    elem_id="demo-footer")
        outputs = [upload, submit, clear, preview, prediction, status]

        def preview_ready(image_path):
            image, result, message = controller.preview(image_path)
            return (gr.update(interactive=True), gr.update(interactive=image is not None),
                    gr.update(interactive=True), image, result, message)

        def predict_ready(image_path):
            image, result, message = controller.predict(image_path)
            # Cho phép thử lại lỗi adapter, nhưng không bật predict cho file hỏng.
            ready = image is not None or controller._read_preview(image_path)[0] is not None
            return (gr.update(interactive=True), gr.update(interactive=ready),
                    gr.update(interactive=True), image, result, message)

        # Khóa ở frontend, không đợi lượt chạy trong hàng đợi. Khi đang predict,
        # không thể đổi/xóa ảnh; callback luôn ứng với ảnh đang hiển thị.
        # Giữ điểm focus đọc được khi các nút bị disabled; không khóa phím Tab.
        focus_status = """
            const region = document.getElementById('demo-status');
            if (region) {
                region.tabIndex = 0;
                region.setAttribute('role', 'status');
                region.setAttribute('aria-live', 'polite');
                region.setAttribute('aria-label', 'Trạng thái demo');
                region.focus({preventScroll: true});
            }
        """
        lock_upload = "() => {" + focus_status + """return [
            {__type__: 'update', interactive: false},
            {__type__: 'update', interactive: false},
            {__type__: 'update', interactive: false}, null, '',
            'Đang chuẩn bị ảnh. Vui lòng đợi trước khi dự đoán hoặc đổi ảnh.'
        ]; }"""
        lock_predict = "() => {" + focus_status + """return [
            {__type__: 'update', interactive: false},
            {__type__: 'update', interactive: false},
            {__type__: 'update', interactive: false}, {__type__: 'update'}, '',
            'Đang dự đoán. Vui lòng đợi trước khi đổi hoặc xóa ảnh.'
        ]; }"""
        clear_ui = """() => [
            {__type__: 'update', value: null, interactive: true},
            {__type__: 'update', interactive: false},
            {__type__: 'update', interactive: true}, null, '', 'Đã xóa ảnh và kết quả.'
        ]"""
        upload.upload(None, outputs=outputs, js=lock_upload, queue=False).then(
            preview_ready, inputs=upload, outputs=outputs, concurrency_id="demo",
            concurrency_limit=1, trigger_mode="multiple")
        submit.click(None, outputs=outputs, js=lock_predict, queue=False).then(
            predict_ready, inputs=upload, outputs=outputs, concurrency_id="demo",
            concurrency_limit=1, trigger_mode="multiple")
        clear.click(None, outputs=outputs, js=clear_ui, queue=False)
        upload.clear(None, outputs=outputs, js=clear_ui, queue=False)
    return demo


def main(argv=None):
    """Chỉ mở loopback; không tạo public share hoặc tự mở trình duyệt."""
    import gradio as gr

    parser = argparse.ArgumentParser(description="Web demo local: MOCK hoặc REAL CPU E0 thử nghiệm.")
    parser.add_argument("--mode", choices=("mock", "real"), default="mock")
    parser.add_argument("--checkpoint", type=Path, help="Checkpoint E0 tin cậy, ngoài Git.")
    parser.add_argument("--real-config", type=Path, help="JSON global P06-A nguyên bản, ngoài Git.")
    args = parser.parse_args(argv)
    if args.mode == "real":
        if args.checkpoint is None or args.real_config is None:
            parser.error("REAL cần cả --checkpoint và --real-config; không tự chuyển sang MOCK.")
        try:
            adapter = E0GradioAdapter.from_paths(args.checkpoint, args.real_config)
        except DemoConfigurationError as error:
            parser.exit(2, f"Lỗi REAL: {error}\n")
    else:
        if args.checkpoint is not None or args.real_config is not None:
            parser.error("Tham số checkpoint/config chỉ dùng với --mode real.")
        adapter = MockAdapter()

    theme = gr.themes.Base().set(
        body_background_fill="#080b17", body_background_fill_dark="#080b17",
        body_text_color="#e6e9f5", body_text_color_dark="#e6e9f5",
        block_label_text_color="#bac2dc", block_label_text_color_dark="#bac2dc",
        block_label_background_fill="#171e33", block_label_background_fill_dark="#171e33",
        background_fill_primary="#111728", background_fill_primary_dark="#111728",
    )
    build_demo(adapter).launch(server_name="127.0.0.1", share=False,
                        inbrowser=False, max_file_size="10mb", css=DEMO_CSS, theme=theme,
                        footer_links=[])


if __name__ == "__main__":
    raise SystemExit(main())
