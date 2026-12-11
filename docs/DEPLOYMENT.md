# Streamlit E2

Ứng dụng chính thức chạy E2 epoch 25 trên CPU FP32. Upload PNG/JPEG hoặc vẽ trên canvas. Hai đường nhập dùng chung P06-A global real-v2, CapsNet, 65 lớp và argmax P06-B. [Website chính thức](https://overlapping-digit-recognition-gvvfdmymyh9ox7ocucnkhk.streamlit.app/)

[PR #40](https://github.com/doonipon/Overlapping-digit-recognition/pull/40) đưa Streamlit E2 vào main và thay thế Gradio của PR #38. Xem [trạng thái bàn giao](FINAL_STATUS.md) và [checklist evidence](evidence/FINAL_HANDOFF_20261211.md).

## Chạy local

Từ repository root với Python 3.12, cài `python -m pip install -r deploy/streamlit-e2e/requirements.txt`. Xin owner hai artifact qua kho Hugging Face **Private** hiện có. Chỉ đưa model inference-only và config vào môi trường chạy. Các checksum nằm trong [hướng dẫn app](../deploy/streamlit-e2e/README.md).

```powershell
$env:E2E_WEIGHTS = '../private-artifacts/e2e-inference-only.pt'
$env:E2E_PREPROCESSING = '../private-artifacts/locked-preprocessing-real-v2.json'
python -m streamlit run deploy/streamlit-e2e/app.py --server.address 127.0.0.1 --server.port 8502 --server.fileWatcherType none
```

## Cấu hình Cloud

Repository `doonipon/Overlapping-digit-recognition`, branch đang triển khai `experiment/streamlit-e2e`, entrypoint `deploy/streamlit-e2e/app.py`. Chọn Python 3.12 và quyền đọc GitHub qua Community Cloud. Cấu hình trong **Advanced settings → Secrets**:

```toml
E2E_ARTIFACT_REPO = "<owner>/<private-model-repository-hiện-có>"
E2E_ARTIFACT_REVISION = "<SHA đầy đủ 40 ký tự chứa hai file đã khóa>"
E2E_ARTIFACT_READ_TOKEN = "<token fine-grained chỉ đọc repository đó>"
```

Dùng repository và revision đang vận hành. Lưu token trong Streamlit Secrets. Ứng dụng xác nhận repo Private, revision và SHA-256 trước strict load rồi cache model trong tiến trình. Git chỉ giữ code và config không nhạy cảm. Môi trường Linux, giới hạn RAM và độ trễ khởi động lại cần kiểm chứng trên deployment đích.

## Chuyển branch khi có quyết định

Sau review và merge được duyệt, kiểm smoke từ main với cùng artifact. Chuẩn bị môi trường Cloud kiểm tra riêng hoặc xác nhận phương án giữ URL với owner trước khi đổi branch. Kiểm HTTPS, upload, canvas và kết quả nhận dạng, đối chiếu SHA artifact và logs, rồi mới chuyển traffic nếu cần. Giữ nguyên app đang phục vụ để rollback. Không đổi commit pin, token hoặc quyền truy cập cùng lúc với chuyển branch.
