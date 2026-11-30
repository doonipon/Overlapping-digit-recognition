# P06-C — Web Demo Gradio local (MOCK)

Bản đầu của Issue #32 chỉ kiểm tra giao diện. **Mọi kết quả mặc định đều là MOCK,
không phải inference, accuracy hoặc evidence nghiệm thu checkpoint thật.**
Mock luôn trả `[3, 8]`, không suy luận nội dung ảnh và không tải model/checkpoint.

## Chạy trên máy cá nhân

Python 3.10+; môi trường đã được kiểm thử thực tế sẽ được ghi trong báo cáo bàn giao.
Từ repository root, dùng PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m overlap_digits.web_demo
```

Mở URL loopback được in trong terminal (thường `http://127.0.0.1:7860`).
Upload ảnh, xem preview rồi nhấn **Dự đoán**. Dùng **Xóa ảnh và kết quả** để bắt đầu
lại. Đổi/xóa ảnh sẽ xóa kết quả trước; ảnh thiếu/hỏng và lỗi adapter trả kết quả
rỗng cùng thông báo. Dừng server bằng Ctrl+C. Không bật public share hoặc GPU.

Gradio nhận file upload; Pillow chỉ kiểm tra khả năng đọc và tạo preview giữ kích
thước gốc. UI **không** resize về 36×36, đảo màu, chuẩn hóa hay tạo tensor cho model.
Giới hạn UI: file tối đa 10 MiB, preview tối đa 16 triệu pixel. Đây là giới hạn tài
nguyên, không phải quy tắc preprocessing hoặc tiêu chí chất lượng ảnh ML.

Phạm vi nhận dạng sau tích hợp: một hoặc hai chữ số, cặp không xét thứ tự và giữ
số lặp, ví dụ `[3]`, `[3,8]`, `[3,3]`. Ảnh từ ba chữ số trở lên ngoài phạm vi;
UI không tuyên bố tự phát hiện hoặc từ chối loại ảnh này.

## Ranh giới tích hợp P06-B

`build_demo(adapter=...)` nhận đối tượng có:

```python
is_mock: bool
predict(image_path: pathlib.Path) -> list[int]
```

Đây là **giao diện UI đề xuất**, chưa phải hợp đồng P06-B đã được các bên chốt.
Adapter nhận duy nhất ảnh gốc, không nhận nhãn thật; trả 1–2 Python int trong 0–9.
UI chỉ sắp tăng dần để hiển thị và giữ số lặp. Không hiển thị độ dài capsule như
xác suất. Adapter thật sau này phải gọi lại preprocessing P06-A và inference
P06-B trên CPU, dùng loader/config P04 để kiểm tra mapping, input size và
preprocessing; không cài lại các bước này trong UI.

Main tại baseline `2426fb4334c246cf90cdb5846fc57e23fa9fb048` có CapsNet và loader
checkpoint P04, nhưng chưa có preprocessing ảnh thật hoặc API inference P06-B.
P06-A ở PR #28 còn OPEN; Issue #24/#25/#32 còn OPEN tại lúc kiểm tra. Do đó CLI
hiện chỉ chạy MOCK; chưa có tùy chọn nạp checkpoint hoặc công bố inference thật.
Không cần tải checkpoint để chạy bản này. Khi API đã chốt, cần bổ sung hướng dẫn
lấy checkpoint/config ngoài Git và evidence CPU thật cho ba nhóm ảnh.

Không thay đổi owner/kế hoạch trong nhiệm vụ UI: Issue #32 mới nhất ghi owner
`doonipon`, khác bảng phân công lịch sử trong PLAN.md. Bản này thực hiện theo
Issue #32 và yêu cầu hiện tại, không sửa PLAN.md.

## Kiểm thử

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_web_demo.py -v
```

Full suite cần thêm dependencies ML hiện hành của repository (PyTorch CPU,
NumPy/Pillow); requirements-demo chỉ dành cho UI. Test dựng Gradio được SKIP rõ
ràng nếu môi trường chưa cài Gradio; các tests controller vẫn chạy với Pillow.
Các fixtures đều là ảnh/predictions MOCK. Các ca gồm nhãn đơn/đôi/lặp, ảnh thiếu,
PNG hỏng CRC, lỗi adapter và xóa kết quả. Chưa thay thế kiểm thử ảnh thật,
checkpoint/config thật, human QA hoặc review độc lập.
