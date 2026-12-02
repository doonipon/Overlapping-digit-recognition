# P06-B — Bàn giao 01/12/2026

**PARTIAL**: API tensor/PNG P04 và adapter request đã kiểm thử bằng E0 thật;
**BLOCKED**: semantic preprocessing real-v2 → checkpoint P04/E0, chưa chạy
nhận dạng ảnh thật. Không nghiệm thu P06-C và không chọn checkpoint chính thức.

## Workspace/source
P06B_workspace: feat/p06b-inference @2426fb4334c246cf90cdb5846fc57e23fa9fb048,
ban đầu6 file P06-B chưa tracked, không staged. Đã lưu snapshot trước sửa.
origin/main hiện4e228cbf6f15b9801a06a353d9627a555728fb45, thêm thay đổi
docs/EVALUATION.md, prediction_report.py và test_predictions.py.
Không tự merge/rebase main mới, không sửa các file P05 đó.

PR28: OPEN/Ready for Review, chưa merge; head
b45dd19c3c4b9058b4b3acc86acb5d486aef73d1.
Worktree kiểm riêng P06B_integration_20261201 detached đúng head, sạch.
Chỉ dùng module preprocessing chính thức tại worktree. Không copy vào P06-B.

Đã đọc AGENTS tại các ancestor (không tìm thấy file), code/tests/docs P06-B,
loader P04, API/tài liệu/tests P06-A, PLAN/ARCHITECTURE/DATA và Issues25/32/24/36.
Real-v2 dùng QA/PH dev100, TH test50. Lượt này không đọc hoặc inference dữ liệu
real-dev/real-test; toàn bộ input xử lý ảnh là fixture MOCK.

## Thay đổi tối thiểu
- inference.py: thêm predict_request, giữ nguyên public API cũ và loader.
- predict.py: thông báo blocker đúng trạng thái config đã khóa, dùng adapter
  để giải thích lý do. CLI thành công vẫn giữ JSON contract cũ.
- test_inference_adapter.py:9 tests envelope/error/blocked/[6,6]/no stale prediction.
- P06_INFERENCE.md: cập nhật trạng thái PR/config và liên kết bàn giao mới.
- P06C_INFERENCE_HANDOFF.md: contract/API/examples/exception/dependency/proposal.
- Hai file evidence mới trong handoff-20261201.
Evidence lịch sử README.md và verification.json ngày27/11 giữ nguyên.

## Kết quả thực chạy

|Suite|PASS|FAIL/ERROR/SKIP|Exit|
|---|---:|---|---:|
|Baseline inference, có E0 binary|17|0/0/0|0|
|Baseline checkpoint|8|0/0/0|0|
|Baseline regression|187|0/0/0|0|
|Sau sửa test_inference*.py|26|0/0/0|0|
|Sau sửa checkpoint|8|0/0/0|0|
|Sau sửa regression|196|0/0/0|0|
|P06-A official preprocessing|31|0/0/0|0|
|P06-A official real_data|15|0/0/0|0|

Các suites giao nhau, không cộng thành số tests độc lập.
Lệnh unit: python -B -X utf8 -m unittest discover -s tests -p "<pattern>" -v,
PYTHONPATH=src, OMP/MKL threads2, P06B_CHECKPOINT trỏ E0 best thật.
P06-A suites chạy từ worktree với PYTHONPATH của worktree.

Harness kết hợp đầu tiên:45/46 PASS,1 FAIL,exit1 ở concurrency subprocess
vì sys.path con không kế thừa package.__path__ bổ sung, thiếu real_data.
Đã giữ log và chạy lại tests nguyên bản từ đúng worktree:31+15 PASS.
Không sửa source/tests P06-A để vượt lỗi.

Python3.13.12, torch2.13.0+cpu, numpy2.5.4, Pillow13.0.0, Windows.
Không cài/thay dependency. Interpreter P04 sẵn có dùng dependencies cũ chỉ đọc.
CLI subprocess: prepared P04 với checkpoint thật exit0; corrupt input exit2;
real-image exit2/BLOCKED. Không traceback hoặc prediction cũ ở lỗi.

## Kiểm tích hợp và checkpoint
Preprocessing Git blob hash1edcade0fd1ece2f91a61644b56f353f462f42e63d9c15e94d1e656501ad0214 khớp pinPR28.
PreprocessingConfig/preprocess_image thật được chạy với sáu kiểu input MOCK.
Output float32 CPU[1,36,36], thêm batch thành[1,1,36,36], range[0,1], nền
đen/bright strokes và determinism PASS. Năm input-error cases bị từ chối.
Không dùng mock để khẳng định loader/forward checkpoint thật.

Checkpoint E0 best epoch5 SHA256
71b96182adb268eb5da52c9b8ac05494f2767a98e9efb4fe10c3a3c194c0a553,
đã tính lại trước/sau, không thay đổi. Dùng để chẩn đoán trên fixture prepared
P04, không chọn làm checkpoint chính thức, không báo accuracy ảnh thật.

Shape/range tương thích kỹ thuật; semantic compatibility **BLOCKED**:
load_model_for_inference(weights_only=True, strict) thực sự báo:
"Checkpoint không khớp preprocessing; từ chối inference để tránh sai mapping/đầu vào".
Config thực chạy:36/28/.08/.025/global/auto, khớp prompt/PR.
JSON real-v2 phát hành chưa có local nên chưa tự kiểm hash08e87c...9430.
Fixture P04 /255 khác tensor real-v2 (max abs1.0), không tuyên bố tương đương.
Không sửa/checkpoint metadata, loader, P06-A hoặc config để ép nạp.

## API bàn giao và blocker
predict_request(session,image,*,input_mode) trả status/prediction/error.
Tensor/PNG chuẩn P04: status ok hoặc error. Raw real-image: status blocked.
Error/blocked luôn prediction=None để UI xóa output cũ, không cache prediction.
Giữ lặp và mapping65 lớp. Capsule length không là probability/confidence.

Cần nhóm trưởng quyết định hợp đồng tách training preprocessing bất biến
khỏi runtime real-v2 transform, pin checkpoint/source/config JSON/decision ID.
Đây chỉ là đề xuất, chưa triển khai bridge hoặc coi semantic đã đạt.
Sau chốt và cho phép tích hợp dependency PR28, mới nối raw-image inference
và kiểm real-dev. Không dùng TH real-test để chọn config/checkpoint.
P06-C có thể dùng contract envelope cho UI/mock được ghi nhãn trong lúc chờ.

## Logs/báo cáo ngoài Git
P06B_evidence_20261201:
before/, before_files.json, baseline.json, final_tests.json, integration.json,
p06a_tests.json (lượt harness lỗi), p06a_official_rerun.json, cli_checks.json,
logs/, integration_check.py và fixture MOCK.
Không ghi đè P06B_evidence cũ hoặc PR37_review/artifacts.

Không stage/commit/push/merge/PR/GitHub write, không train và không sửa repo gốc.
Hướng dẫn đầy đủ: ../../../P06C_INFERENCE_HANDOFF.md.
