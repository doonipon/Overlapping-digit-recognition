# B3 Review Addendum — Evidence update sau Colab

## Tính chất tài liệu
Đây là addendum đọc lại dữ liệu trong các tệp được người dùng gửi. Không chạy lại Colab, smoke test hay unittest trong phiên tổng hợp này. Giữ nguyên mọi file trong thư mục `B3/` từ gói ZIP gốc để bảo toàn chứng cứ và log lỗi ban đầu. Kết luận PASS từ log là kết luận hỗ trợ bởi chứng cứ được cung cấp, không phải chứng nhận nguồn độc lập từ người viết addendum.

## B3.1
- Notebook ban đầu trong `B3/notebooks/` có 10 code cells nhưng chưa có outputs (trạng thái trước khi Quỳnh Anh chạy).
- Notebook đã chạy được gửi riêng: `B3/review_addendum/B3_1_P03_Independent_Forward_Colab_EXECUTED.ipynb`; chứa outputs của cả 10 code cells. `execution_count` trong file export vẫn là `null` (đặc điểm bản export), không thể dùng để chứng minh thứ tự/nhân dạng người chạy.
- Thay đổi source duy nhất giữa hai notebook nằm ở cell đọc dữ liệu: `MANIFEST_REL = "manifest.jsonl"` → `MANIFEST_REL = "manifest_pilot.jsonl"`.
- JSON `B3/review_addendum/B3_1_P03_Colab_Evidence_from_notebook.json` khớp chính xác giá trị JSON được in trong Cell 10 của notebook đã chạy (so sánh object JSON).
- Evidence status `PASS`; runner tự khai báo `QuynhAnh17122006`; P03 SHA `797a8dea8f78f5242350d2ca6d0922ad5f6580f5`.
- Bốn ảnh PNG P02 từ manifest pilot, class IDs `[3,37,42,50]`, input `[4,1,36,36]`, dtype float32; Conv1 `[4,64,28,28]`; Conv2 `[4,64,10,10]`; PrimaryCaps `[4,800,8]`; votes `[4,800,65,16]`; DigitCaps `[4,65,16]`; scores `[4,65]`; finite/range checks PASS.
- Python 3.13.18, PyTorch 2.14.1+cpu, CPU. Prediction untrained không dùng đánh giá accuracy.

## B3.2 và hồi quy
- `B3/logs/B3_2_Integration_Smoke.json` báo PASS, cả manual và engine PASS, 5/5 gradient và optimizer step; test dùng **synthetic** input trên CPU FP32, không phải pilot P02.
- `B3/logs/B3_Regression_WithGit.log` in `Ran 123 tests`, `OK`, `B3_COUNTS 123 0 0 0`; JSON exit code 0.
- `B3/logs/B3_Regression.log` lưu lượt chạy đầu `FAILED (failures=3, errors=6)` do workspace thiếu `.git`.
- Toàn bộ 14 tệp trong `B3/reports/B3_Deliverable_Manifest.json` có bytes và SHA-256 khớp dữ liệu trong ZIP đầu vào.

## Kết luận
B3.1 và B3.2 PASS **theo bằng chứng đã cung cấp**. B3.3 đã có comment draft cập nhật và gói bằng chứng, nhưng **chưa được đăng trên GitHub và Minh Phương chưa re-review/approve**. Giữ PR #31 Open/Draft.
