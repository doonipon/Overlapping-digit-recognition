"""CLI CPU cho PNG P04 và ảnh raw qua adapter E0/P06-A chính thức."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from .e0_adapter import ExperimentalE0Session
from .inference import InferenceError, InferenceSession, read_p04_png, predict_request

P06A_GLOBAL_SHA256 = "08e87cb3f00d3b2694dc888c079bc372f60115986d156dbd4a370dd30a0f9430"


def _read_real_config(path: str) -> dict:
    """Đọc JSON global gốc và kiểm hash trước khi chuyển cho adapter."""
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != P06A_GLOBAL_SHA256:
        raise InferenceError("SHA-256 JSON global không khớp bản P06-A đã khóa.")
    try:
        config = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeError) as error:
        raise InferenceError("JSON global không hợp lệ hoặc không phải UTF-8.") from error
    if not isinstance(config, dict):
        raise InferenceError("JSON global phải là một object.")
    return config


def main(argv: list[str] | None = None) -> int:
    """Xuất JSON khi thành công; lỗi đầu vào trả mã 2, không in traceback."""
    parser = argparse.ArgumentParser(
        description="CapsNet CPU: PNG P04 hoặc ảnh raw → 1 hoặc 2 nhãn; điểm không là xác suất.",
        epilog="Ảnh ≥3 chữ số ngoài phạm vi; không có cơ chế tự phát hiện/từ chối.",
    )
    parser.add_argument("--image", required=True, help="Đường dẫn ảnh đầu vào.")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint P04/E0 tin cậy ngoài Git.")
    parser.add_argument("--config", help="JSON khớp checkpoint['config'], chỉ dùng cho p04-png.")
    parser.add_argument("--real-config", help="JSON global P06-A gốc đã khóa, bắt buộc với real-image.")
    parser.add_argument("--input-mode", required=True, choices=("p04-png", "real-image"))
    args = parser.parse_args(argv)
    try:
        if args.input_mode == "real-image":
            if not args.real_config:
                raise InferenceError("real-image cần --real-config trỏ tới JSON global P06-A gốc.")
            if args.config is not None:
                raise InferenceError("Không dùng --config checkpoint cho real-image; hãy dùng --real-config.")
            config = _read_real_config(args.real_config)
            session = ExperimentalE0Session.from_e0_checkpoint(
                args.checkpoint, preprocessing_config=config)
            response = predict_request(session, args.image, input_mode="real-image")
            if response["status"] != "ok":
                raise InferenceError(response["error"]["message"])
            result = dict(response["prediction"])
        else:
            if args.real_config is not None:
                raise InferenceError("--real-config chỉ dùng cho real-image.")
            image = read_p04_png(args.image)
            session = InferenceSession.from_checkpoint(args.checkpoint, config_path=args.config)
            result = session.predict_tensor(image)
        result["input_mode"] = args.input_mode
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0
    except (InferenceError, RuntimeError, OSError) as error:
        print(f"Lỗi P06-B: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
