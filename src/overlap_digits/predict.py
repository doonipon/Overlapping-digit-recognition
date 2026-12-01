"""CLI tối thiểu P06-B cho PNG chuẩn P04, chưa tích hợp ảnh thật P06-A."""
import argparse
import json
import sys

from .inference import InferenceError, InferenceSession, read_p04_png, predict_request


def main(argv: list[str] | None = None) -> int:
    """In JSON khi thành công; lỗi người dùng trả mã 2, không in traceback."""
    parser = argparse.ArgumentParser(
        description="CapsNet CPU: PNG P04 36×36 → 1 hoặc 2 nhãn; điểm không là xác suất.",
        epilog="Ảnh ≥3 chữ số ngoài phạm vi; không có cơ chế tự phát hiện/từ chối.",
    )
    parser.add_argument("--image", required=True, help="Đường dẫn PNG đầu vào.")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint P04 tin cậy ngoài Git.")
    parser.add_argument("--config", help="JSON khớp chính xác checkpoint['config'] (tùy chọn).")
    parser.add_argument("--input-mode", required=True, choices=("p04-png", "real-image"))
    args = parser.parse_args(argv)
    try:
        if args.input_mode == "real-image":
            blocked = predict_request(None, args.image, input_mode="real-image")
            raise InferenceError(blocked["error"]["message"])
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
