# P06-C — Web Demo Gradio local trên CPU

**MOCK mặc định** luôn trả `[3, 8]`, không suy luận hoặc nạp checkpoint.
**REAL opt-in** gọi E0 thử nghiệm của P06-B trên CPU. REAL có domain shift,
chưa nghiệm thu chất lượng nhận dạng; không hiển thị điểm capsule như confidence.
Lỗi REAL không được chuyển ngầm sang MOCK. Scope theo Issue #32; trả được
prediction không có nghĩa Issue đã được nghiệm thu.

## Cài và chạy

Python 3.10+; từ repository root, PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m overlap_digits.web_demo
```

Mở URL loopback in trong terminal, thường `http://127.0.0.1:7860`.
Upload ảnh, xem preview, chọn Dự đoán; Xóa để bắt đầu lại. Dừng bằng Ctrl+C.
Trong lúc preview/predict chạy, upload/Predict/Clear bị khóa; đợi mở lại trước
khi đổi ảnh. Focus tới vùng trạng thái; Shift+Tab về Clear rồi Predict sau mở
khóa. Không có focus trap, public share hoặc yêu cầu GPU.

REAL cần PyTorch CPU, NumPy/Pillow và Gradio. Nếu môi trường mới chỉ có UI:

```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install numpy pillow
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
.\.venv\Scripts\python.exe -m overlap_digits.web_demo --mode real --checkpoint "C:\p06-artifacts\best.pt" --real-config "C:\p06-artifacts\locked-preprocessing-real-v2.json"
```

Đường dẫn trên là ví dụ, phải thay bằng artifact tin cậy được cấp quyền, ngoài
Git: E0 từ bàn giao PR #37, JSON global từ real-v2 PR #28. Không chọn checkpoint
chỉ theo tên best.pt; không tạo config thay thế hoặc sửa whitespace JSON.
File thiếu/sai hash/metadata làm startup exit 2 trước khi mở server, không fallback.

- E0 epoch 5 SHA-256: `71b96182adb268eb5da52c9b8ac05494f2767a98e9efb4fe10c3a3c194c0a553`.
- JSON global SHA-256: `08e87cb3f00d3b2694dc888c079bc372f60115986d156dbd4a370dd30a0f9430`.
- Mapping: `62a73751767c026b6b163226072d9e9fa7381a13`.
- Giữ metadata checkpoint p04-png-v1; config ảnh thật global 36×36, content 28,
  threshold 0.08, noise floor 0.025, invert auto được kiểm riêng, không tráo metadata.

## Hợp đồng UI và ranh giới

`build_demo(adapter=...)` nhận `is_mock: bool` và
`predict(image_path: pathlib.Path) -> list[int]`. Adapter chỉ nhận ảnh gốc,
không nhận nhãn thật. UI kiểm 1–2 Python int 0–9, sắp tăng và giữ số lặp.

`E0GradioAdapter.from_paths()` dùng lại cổng kiểm JSON của CLI P06-B và
`ExperimentalE0Session.from_e0_checkpoint()`, nạp session một lần trước khi
phục vụ. Mỗi request gọi `predict_request(session, original_path,
input_mode="real-image")`. Chỉ status ok được chuyển thành labels; error/blocked
báo lỗi UI an toàn và xóa kết quả cũ. Provenance có qua `adapter.provenance`.
Không dùng subprocess CLI hoặc nạp checkpoint mỗi lần bấm.

Yêu cầu checkout có P06-A và PR #39 (main 74b8c224 hoặc mới hơn), cùng UI PR #38.
Không ghép hai checkout bằng PYTHONPATH để thay cho tích hợp. P06-A, CapsNet,
mapping và loader chạy nguyên vẹn; UI không resize/normalize ảnh. Pillow chỉ
kiểm khả năng đọc và tạo preview nguyên kích thước.

Giới hạn UI: 10 MiB/file, 16 triệu pixel preview; đây là giới hạn tài nguyên.
Ảnh thiếu/hỏng, PNG hỏng CRC và lỗi request không giữ prediction cũ. REAL nêu
rõ chế độ thử nghiệm; không dùng real-test TH để chọn config/checkpoint hoặc
thay đổi theo kết quả. Chỉ hỗ trợ một/hai chữ số, không xét thứ tự và giữ cặp
lặp; ảnh ≥3 chữ số ngoài phạm vi, không tự phát hiện/từ chối hoặc tách ảnh.

## Kiểm thử và evidence

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p "test_web_demo*.py" -v
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

Tests adapter dùng fixture được đánh dấu, không phải checkpoint/accuracy thật.
Tests dựng Gradio SKIP rõ nếu thiếu dependency UI. Full suite cần dependencies
ML hiện hành. Evidence REAL phải ghi source/fingerprint, hash artifact,
sample IDs real-dev, nhãn thật và prediction riêng, replay, lỗi và môi trường.
Không commit ảnh, checkpoint, config phát hành, logs hoặc output thô.
Human QA và screen reader ghi riêng với browser automation. Inference thành
công không chứng minh nhãn đúng hoặc chất lượng đạt. Giữ owner/phân công theo
Issue #32; không thay kế hoạch hoặc phần việc P06-A/P06-B.
