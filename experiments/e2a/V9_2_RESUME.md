# Tiếp tục E2-E từ checkpoint trên Kaggle

1. Cập nhật source dataset đang dùng bằng `e2_source_v1.zip` của **v9.2** và import notebook v9.2. Khởi động kernel mới. Chỉ gắn một source dataset, packed dataset cũ `phngngbchminh/e2-packed-e1-e0-v1` và `phngngbchminh/e1-owner-approval`. Giữ checkpoint sink `phngngbchminh/e2e-capsnet-checkpoints` Private và ngoài Input. Dừng phiên training cũ nếu nó còn chạy.
2. Chọn T4 với quota đã xác nhận. Cell cấu hình v9.2 đã đặt `EXPERIMENT='E2-E'`, `MODE='resume'`, `RUN_ID='e2e-120k-run01'`; CPU preflight, checkpoint preflight, GPU benchmark, training và xác nhận quota đều bật. Chọn **Run All**. Để chỉ kiểm tra và đo benchmark, đặt `RUN_TRAINING=False`.
3. Notebook phải đọc được snapshot remote epoch 22 trở lên, cùng run, Manifest, config và danh tính huấn luyện. Hai lần đọc phải khớp cùng epoch và receipt SHA. Sau khi chép vào thư mục phiên mới, notebook kiểm tra lại SHA từng file. Chỉ resume khi benchmark đạt cổng 600 giây, trong ngân sách 7.200 giây.
4. Với snapshot epoch 22, tìm `E2_RESUME_STATE_VERIFIED` ghi `next_epoch=23` và `global_step=330000`, theo sau là `E1_EPOCH_START epoch=23/30`. Mỗi epoch mới chỉ được tính là lưu bền vững sau dòng `Checkpoint fresh read-back PASS`.

Full release ZIP SHA thay đổi. Hash danh tính trong checkpoint không đổi vì source huấn luyện E1 và hai file E2 dùng để tính danh tính (`train.py`, `sampling.py`) giữ nguyên. Checkpoint loader mới xác thực thêm `code_commit` và `run_id` trước khi nạp weights. Không sửa metadata hay nới lỏng kiểm tra hash của checkpoint cũ.

Để kiểm chứng epoch 22 độc lập ở local, tải nguyên **một version** của checkpoint dataset epoch 22, gồm `last.pt`, `best.pt`, `history.json`, `benchmark.json`, `best_validation.json`, `checkpoint_receipt.json` và `checkpoint_receipt.sha256`. File local hiện có thuộc hai epoch khác nhau và không thể dùng chung.
