# Biên bản bàn giao ngày 11/12/2026

Baseline kiểm tra là `main` tại `26ca209dea4d640c8684826d0548900b7d6a8e57` sau [PR #40](https://github.com/doonipon/Overlapping-digit-recognition/pull/40).

## Kiểm tra lặp lại trên baseline

| Kiểm tra | Kết quả |
| --- | --- |
| `python -B -X utf8 scripts/verify_final_evidence.py` | PASS, exit 0. 54 SHA-256 và 12 Prediction CSV với 19.950 dòng. Coverage, mapping nhãn, cả hai metrics và các nhóm/overlap khớp evidence đã commit. |
| `python -B -X utf8 -m unittest discover -s tests -p test_metrics.py` | 16 PASS, exit 0 |
| `python -B -X utf8 -m unittest discover -s tests -p test_predictions.py` | 21 PASS, exit 0 |
| `python -B -X utf8 -m unittest discover -s tests -p "test_inference*.py"` | 25 PASS, 1 SKIP, exit 0. Lượt này không truyền checkpoint E0 riêng tư. |

Môi trường Windows, Python 3.12.16 với `PYTHONPATH=src;.`. Bộ kiểm tra đọc evidence đã commit. Lượt bàn giao không chạy lại inference trên ảnh test hoặc huấn luyện.

## Checklist nghiệm thu

- [x] **#23** Schema và coverage Prediction CSV theo manifest, metrics P05-A, tổng và nhóm ảnh đơn/đôi, chỉ mục ảnh lỗi có nhãn thật/dự đoán, quy tắc chọn theo sample ID, báo cáo và provenance. Kiểm tra [bộ evidence cuối](final/README.md), [metrics nhóm](final/evaluation/metrics.csv), [chỉ mục lỗi](final/evaluation/errors/index.csv) và [audit dữ liệu](final/provenance/data_audit.json). Tập test đã khóa chỉ dùng đánh giá theo provenance ghi nhận. Review độc lập [PR #35](https://github.com/doonipon/Overlapping-digit-recognition/pull/35) bao phủ phần grouped report và metrics.
- [ ] **#23 chưa xác minh** Phân tích riêng ít nhất một nhóm lỗi bởi từng thành viên và review độc lập toàn bộ evidence tích hợp của PR #40.
- [x] **#25** [CLI/API hướng dẫn tái lập](../P06_INFERENCE.md), nạp strict checkpoint E0 với cấu hình P06-A global đã khóa và CPU inference. [Evidence CLI](p06b/cli-real-20261201/README.md) ghi lệnh, ba nhóm ảnh real-dev chạy thành công và tám ca lỗi exit 2. Hai dự đoán sai trong ba ví dụ được giữ nguyên. [PR #39](https://github.com/doonipon/Overlapping-digit-recognition/pull/39) có approval kỹ thuật của doonipon dựa trên kiểm tra source/diff và evidence.
- [ ] **#25 chưa xác minh** Lượt chạy độc lập của reviewer từ README trên HEAD sau UP. Các kiểm thử dùng checkpoint thật được dẫn ở trên là evidence triển khai đã lưu.
- [x] **#32** Phương án chính thức là [Streamlit E2](../DEPLOYMENT.md). Hướng dẫn gồm CPU, artifact riêng tư, Upload/Vẽ và giới hạn nhận dạng 1–2 chữ số. QA local trước UP của PR #40 đã nạp strict checkpoint E2 epoch 25 và kiểm thử hai chế độ với inference thật. [Ảnh giao diện](final/report_figures/streamlit-interface.png) và [kết quả đánh giá CPU](final/evaluation/REPORT.md) thuộc phạm vi evidence tương ứng.
- [ ] **#32 chưa xác minh** Chạy lại E2 Cloud trong phiên bàn giao hoặc chuyển deployment sang `main`, kiểm thử từng ca lỗi và từng nhóm ảnh trong một phiên Cloud, và kiểm thử/review độc lập của Quỳnh Anh cho bản Streamlit E2. Approval Gradio MOCK trên [PR #38](https://github.com/doonipon/Overlapping-digit-recognition/pull/38) giữ nguyên phạm vi lịch sử.

## Kết quả trước UP và quyết định owner

[PR #40](https://github.com/doonipon/Overlapping-digit-recognition/pull/40) lưu kết quả pre-UP từ môi trường sạch gồm 461 PASS, 0 FAIL và 3 SKIP trên 464 test. Hai ca SKIP cần fixture placement E1 lịch sử và một ca kiểm notebook pilot E1 cũ. PR ghi nhận strict load và parity E2 inference-only, QA local Upload/Vẽ với checkpoint thật và truy cập giao diện Cloud từ một phiên Chrome không đăng nhập. Kết quả đó thuộc lần kiểm tra pre-UP. GitHub check `p04-unit-tests` của PR #40 thành công, riêng với kết quả local.

Owner cho phép chốt #23, #25 và #32 với bằng chứng hiện có và các giới hạn được giữ trên checklist. PR #38 được đóng vì giao diện Gradio đã được thay thế. Quyết định này là biên bản bàn giao, còn các mục chưa xác minh giữ nguyên trạng thái.
