# Trạng thái bàn giao cuối ngày 11/12/2026

Bản sản phẩm cuối đã vào `main` qua [PR #40](https://github.com/doonipon/Overlapping-digit-recognition/pull/40), merge commit `26ca209dea4d640c8684826d0548900b7d6a8e57`. Giao diện chính thức là **Streamlit E2**, dùng checkpoint epoch 25 trên CPU FP32, hỗ trợ tải ảnh và vẽ trực tiếp. Xem [hướng dẫn triển khai](DEPLOYMENT.md) và [báo cáo đánh giá](evidence/final/evaluation/REPORT.md).

| Hạng mục | Kết luận bàn giao | Bằng chứng và giới hạn |
| --- | --- | --- |
| [#23 P05-B](https://github.com/doonipon/Overlapping-digit-recognition/issues/23) | Đóng theo quyết định owner | PR #35 được Quỳnh Anh approve cho phần tích hợp metrics. Evidence tích hợp trên main có 12 Prediction CSV, coverage theo manifest, metrics nhóm và overlap, ảnh lỗi và kiểm tra khóa test. Chưa xác minh việc từng thành viên phân tích riêng một nhóm hoặc review độc lập bộ evidence tích hợp. |
| [#25 P06-B](https://github.com/doonipon/Overlapping-digit-recognition/issues/25) | Đóng phạm vi inference kỹ thuật | PR #39 được doonipon approve trước merge. Evidence CLI/API E0 trên CPU bao phủ ba nhóm real-dev và xử lý lỗi đầu vào. Approval đối chiếu code và evidence triển khai. Chưa xác minh một lượt chạy độc lập của reviewer từ README trên HEAD sau UP. |
| [#32 P06-C](https://github.com/doonipon/Overlapping-digit-recognition/issues/32) | Đóng theo quyết định owner với Streamlit E2 là phương án thay thế | QA local trước UP đã chạy tải ảnh và vẽ với checkpoint E2 thật. Chưa xác minh một lượt chạy lại độc lập của Quỳnh Anh cho Streamlit E2. |
| [PR #38 Gradio](https://github.com/doonipon/Overlapping-digit-recognition/pull/38) | Đóng vì PR #40 đã thay thế Gradio | PR #38 chưa merge. Approval của Quỳnh Anh tại `44225014c09b40d594d2cc797d38de3a59c6ca02` chỉ áp dụng cho Gradio UI MOCK. |

Owner quyết định chốt ba Issue với các giới hạn trên. GitHub ghi nhận PR #40 đã merge và check `p04-unit-tests` thành công. Hai yêu cầu review trên PR #40 chưa có review đã nộp tại thời điểm bàn giao.

[Checklist và biên bản evidence](evidence/FINAL_HANDOFF_20261211.md) phân biệt kiểm tra mới với kết quả đã lưu. [PLAN](PLAN.md) và [lưu trữ](archive/INITIAL_TASKS.md) giữ lịch sử phân công, mốc và thiết kế ban đầu.
