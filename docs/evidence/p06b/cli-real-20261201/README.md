# Evidence CLI real-image — 01/12/2026

PASS kỹ thuật:16 tests CLI mới và278 tests tích hợp PASS,exit0,không SKIP.
CLI gọi lại E0 factory/strict loader/P06-A global và predict_request.
Đã chạy python -m overlap_digits.predict bằng subprocess thật trên3 ảnh dev
được chọn theo ID nhỏ nhất mỗi nhóm,không chọn theo prediction đúng/sai.
Giữ nguyên tất cả prediction kể cả sai;không gọi API thay cho demo CLI.

- single: ph_01, nhãn [0], dự đoán [0], exit0.
- double_diff: ph_18, nhãn [2, 7], dự đoán [7], exit0.
- double_same: ph_34, nhãn [0, 0], dự đoán [0, 9], exit0.

Cả3 IDs khớp lượt smoke cũ.8 ca lỗi CLI trảexit2,stdout không prediction,
stderr có thông báo và không traceback. Không dùng ảnhTH.
Không tính accuracy mới từ3 mẫu;40%/71% và smoke100 dev là evidence lịch sử.

Logs đầy đủ dưới output/cli-real-20261201-01/:cli_tests.log,integrated_tests.log,
demo_logs/,cli_smoke.json;harness run_cli_smoke.py ghi từng lệnh/cwd/thời gian.
Xem docs/P06_INFERENCE.md để chạy Windows PowerShell từ checkout tích hợp.
Không stage/commit/push hoặc cập nhật PR39 trong lượt này.
