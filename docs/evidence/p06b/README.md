> **Final pre-UP 01/12/2026:** main41d7f22 tích hợp P06-B PASS262/262 regression mới; smoke100/100,0 lỗi,exit0,2.753 giây; IDs100/100 khớp lượt trước. Xem evidence pre-up-20261201 và output/pre-up-20261201-01/. Không coi40%/71% là accuracy nghiệm thu.

> Cập nhật 01/12/2026: CPU smoke real-dev mới PASS100/100 QA/PH,0 lỗi,exit0; all-label40%,digit-count71% chỉ mô tả dev.212 tests PASS kế thừa, không chạy lại trong smoke. Xem output/real-dev-smoke-20261201-02/ và docs/P06B_E0_ADAPTER.md. Nội dung dưới đây là evidence lịch sử, không xóa/sửa kết quả BLOCKED cũ.

# P06-B — Evidence triển khai khung inference CPU

Ngày kiểm tra: 27/11/2026, Asia/Saigon.
Trạng thái: **PARTIAL đối với toàn bộ Issue #25**; khung tensor/PNG P04 đã kiểm thử.
Chưa nghiệm thu demo ảnh thật; không tuyên bố accuracy.

## Source và phạm vi
Clone triển khai riêng: P06B_workspace, branch feat/p06b-inference.
Base/HEAD: 2426fb4334c246cf90cdb5846fc57e23fa9fb048 (main đã đọc tại lúc bắt đầu).
Các file P06-B còn untracked/chưa staged, chưa commit. Không sửa main hay repo gốc.

Đã kiểm tra trực tiếp Issue #25, #24, #32, PR #28 và tài liệu
PLAN/ARCHITECTURE/DATA/P01_ACCEPTANCE, evidence P04, code labels/models/checkpoint/tests.
Không có module inference P06-B sẵn trên base; predictions.py/prediction_report.py
là P05-B, được giữ nguyên.

PR #28: Open/Draft, chưa merge; head b06c9478edefc784fedeee560cbdac003b8b80ab.
Diff từ merge-base với main chỉ thêm 4 file P06-A:
preprocessing.py, test_preprocessing.py, P06_PREPROCESSING.md, demo_preprocessing.ipynb.
Không tích hợp/copy/sửa các file đó. Baseline polarity/bbox/resize/pad cần chốt
real-dev; không được coi đồng nhất với p04-png-v1: uint8/255.

## Kết quả đã chạy
Python 3.13.12, PyTorch 2.13.0+cpu, NumPy 2.5.4, Pillow 13.0.0.
Dùng interpreter P04 đã có, không cài/thay packages. PYTHONPATH trỏ src clone mới,
-B/PYTHONDONTWRITEBYTECODE=1, OMP/MKL threads=2.

Prefix lệnh: python -B -X utf8 -m unittest discover -s tests.

| Pattern/lượt | Tests run | PASS | FAIL | ERROR | SKIP | Exit |
|---|---:|---:|---:|---:|---:|---:|
| -p test_inference.py -v | 17 | 16 | 0 | 0 | 1 | 0 |
| -p test_training_checkpoint.py -v | 8 | 8 | 0 | 0 | 0 | 0 |
| -p test_*.py -v, lượt đầu | 187 | — | 0 | 3 | 1 | 1 |
| -p test_*.py -v, chạy lại | 187 | 186 | 0 | 0 | 1 | 0 |

Không cộng các lượt thành số tests riêng biệt.
Ba lỗi lượt đầu là PermissionError/WinError32 trong TemporaryDirectory cleanup
của tests mapping checkout cũ: dirty_tracked_and_staged (staged=False),
fresh_clone_fetch_cache_and_repeat, import_failure_restores_state.
Chạy lại cùng source/tests với thư mục tạm mới ở Windows Temp đạt exit0.
Chưa xác định process giữ file handle trong lượt đầu; không sửa tests cũ,
không tắt kiểm tra hoặc biến lỗi thành SKIP.

CLI gọi qua module thực tế: --help exit0, ảnh thiếu exit2,
--input-mode real-image exit2/PENDING; cả 3 không có traceback.
Các test CLI thành công dùng model fixture có đầu ra kiểm soát.

## Phân biệt bằng chứng
- Model giả: kiểm argmax theo chuẩn L2/decode [3], [3,8], [3,3],
  giữ lặp, CPU/eval/inference_mode, errors, CLI.
- Checkpoint fixture: cấu trúc checkpoint P04, disk round-trip, weights_only,
  metadata mismatches, strict state_dict, config exact match.
- CapsNet kiến trúc thật: một test forward CPU với checkpoint trọng số
  khởi tạo ngẫu nhiên CHƯA TRAIN. Không phải evidence dùng model đã học.
- Binary đã train: test P06B_CHECKPOINT SKIP vì chưa được chỉ định và không
  tìm thấy .pt trong các thư mục dự án local. Không tải checkpoint riêng tư.
- Metadata best.pt công bố trong Git P04 đã được đọc: preprocessing
  p04-png-v1/uint8/255, input_size [1,36,36], mapping62a737... khớp thiết kế.
  Đọc JSON không được gọi là mở checkpoint binary thật.
- Chưa có ảnh thật/accuracy/prediction evidence của model đã train.

## Nơi lưu log
Logs đầy đủ ngoài Git trong thư mục P06B_evidence cùng cấp P06B_workspace:
inference.log, checkpoint.log, regression.log (giữ lượt lỗi),
regression_retry_01/regression.log, test_results.json,
regression_retry_01/result.json, cli_checks.json, environment.json.
verification.json ở đây là tóm tắt nhỏ để review, không thay log đầy đủ.

## An toàn và việc còn chờ
Chỉ thêm inference.py, predict.py, test_inference.py, P06_INFERENCE.md và
hai file evidence P06-B. Không sửa model P03, training P04, metrics P05,
preprocessing P06-A, UI P06-C, .gitignore hoặc dependency config.
Repo gốc giữ feat/p03-integrated-model @49eaba2e..., ?? images/ và ?? rel.pl.
P05A giữ feat/p05a-metrics @b3795d66..., working tree sạch.
Không stage/commit/push/merge/PR/comment/đóng issue, không train.
Không xóa hay ghi đè evidence, ảnh hoặc checkpoint.

Cần nhóm xác nhận tương thích P06-A và khóa real-dev; cung cấp checkpoint
tin cậy cùng ảnh thật có nhãn/nguồn; sau đó kiểm thử binary và demo ba nhóm
trước khi reviewer doonipon chạy lại hướng dẫn. PR/commit/push cần duyệt riêng.

Hướng dẫn API/CLI và tái lập: ../../P06_INFERENCE.md.
