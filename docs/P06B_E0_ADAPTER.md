## CLI ảnh raw — bổ sung theo review PR #39 (01/12/2026)

CLI real-image gọi lại factory E0 và predict_request. API P06-C, adapter và loader P04 không đổi. Những đoạn BLOCKED phía dưới là baseline lịch sử trước bổ sung CLI, không phải hướng dẫn hiện hành.

### Chạy từ đầu trên Windows PowerShell

Dùng checkout tích hợp có P06-A chính thức trên main và các file P06-B mới. Branch P06-B trên base cũ chưa tự có P06-A. Không dùng hai PYTHONPATH để giả lập package đã tích hợp; lượt kiểm chứng dùng clone cách ly có fingerprint riêng.

```powershell
Set-Location "C:/demo/p06b-integrated"
python -m venv .venv
./.venv/Scripts/python.exe -m pip install torch numpy pillow
$env:PYTHONPATH = "src"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
./.venv/Scripts/python.exe -B -m overlap_digits.predict --input-mode real-image --image "C:/demo-data/qa/qa_01.png" --checkpoint "C:/checkpoints/best.pt" --real-config "C:/demo-data/locked-preprocessing-real-v2.json"
```

Đây là đường dẫn ví dụ. Dùng ảnh được cấp phép, best.pt E0 tin cậy và JSON global nguyên bản từ bàn giao; CLI không tải file hay tự tạo config. Không copy data/checkpoint vào Git. Có thể dùng môi trường Python hiện có thay vì tạo .venv mới.

--real-config bắt buộc cho real-image. CLI kiểm SHA-256 bytes JSON cố định 08e87cb3f00d3b2694dc888c079bc372f60115986d156dbd4a370dd30a0f9430, sau đó adapter kiểm giá trị global. Đổi whitespace JSON cũng đổi hash; dùng đúng file đã phát hành. --config vẫn dành riêng cho checkpoint config nhánh p04-png.

Checkpoint E0 được khóa SHA-256 71b96182adb268eb5da52c9b8ac05494f2767a98e9efb4fe10c3a3c194c0a553. Không sửa metadata/weights hoặc strict validation.

stdout thành công là object JSON gồm class_id, labels, scores (65 số), capsule_score, run_id và input_mode=real-image. Ví dụ schema minh họa (không phải prediction mới):
`{"class_id":3,"labels":[3],"scores":"<65 số thực>","capsule_score":0.5,"run_id":"<run E0>","input_mode":"real-image"}`.

Nhãn giữ số lặp. Điểm capsule dùng xếp hạng, không phải xác suất/confidence đã hiệu chuẩn. Ảnh từ ba chữ số trở lên ngoài phạm vi, chưa có cơ chế tự phát hiện/từ chối.

Ảnh/checkpoint/config thiếu hoặc sai, ảnh trống/hỏng, thiếu P06-A và lỗi preprocessing/inference trả exit2, thông báo tiếng Việt trên stderr, stdout không có prediction thành công. Thiếu tham số bắt buộc do argparse cũng exit2.

Luồng p04-png giữ cách nạp/đọc/scale cũ. Không truyền --real-config vào p04-png. Các số 40%/71% từ smoke lịch sử chỉ mô tả real-dev, không phải accuracy nghiệm thu. Evidence CLI bổ sung được ghi riêng.

> **Final pre-UP 01/12/2026:** main41d7f22 tích hợp P06-B PASS262/262 regression mới; smoke100/100,0 lỗi,exit0,2.753 giây; IDs100/100 khớp lượt trước. Xem evidence pre-up-20261201 và output/pre-up-20261201-01/. Không coi40%/71% là accuracy nghiệm thu.

# P06-B — adapter E0 thử nghiệm, 01/12/2026

## Kết quả mới — smoke real-dev đã gỡ blocker
Lượt output/real-dev-smoke-20261201-01/ BLOCKED vì thiếu artifact được giữ nguyên.
Lượt output/real-dev-smoke-20261201-02/ dùng ZIP chính thức đã PASS data gate và
CPU smoke: 100/100 QA/PH thành công, 0 lỗi, exit0, 3.24994 giây. All-label40/100,
digit-count71/100 chỉ mô tả dev, không nghiệm thu chất lượng. Không đọc ảnh TH.
ZIP, manifest dev, split/finalization lock, collection, JSON global khớp hash
công bố; CRC chỉ109 entries metadata/dev (không testzip toàn ZIP).
Checkpoint và source giữ nguyên.212/212 regression PASS là lượt adapter trước,
không phải tests chạy lại trong smoke.
JSON global gốc SHA256:
08e87cb3f00d3b2694dc888c079bc372f60115986d156dbd4a370dd30a0f9430.
Prediction CSV/JSONL, data_gate.json, smoke_result.json và report A–J nằm trong
output/real-dev-smoke-20261201-02/. Các log/báo cáo BLOCKED cũ không bị sửa.
Kiểm thử main mới được ghi riêng ở gói pre-up, không suy từ smoke này.

## Baseline adapter trước smoke (giữ làm lịch sử)
Trạng thái: adapter opt-in đã triển khai; xem evidence mới trong
output/e0-adapter-20261201-01. Chưa nghiệm thu chất lượng ảnh thật.
Các báo cáo handoff cũ được giữ như lịch sử, không thay đổi kết quả đã có.

## Hai hợp đồng độc lập
Checkpoint duy nhất được hỗ trợ: best.pt E0 epoch 5:
SHA-256 71b96182adb268eb5da52c9b8ac05494f2767a98e9efb4fe10c3a3c194c0a553.
Source 832bdb0c6e29f13576785b2aececb5a56be081de; run_id
experiment-32500-val3250-test3250-wd-es-v1.
Hash, epoch, source, run_id, mapping và input_size được kiểm. Loader chính thức
P04 dùng weights_only=True, CPU và strict state_dict; preprocessing đối chiếu
checkpoint vẫn là {"version":"p04-png-v1","scale":"uint8/255"}.
Không sửa checkpoint hoặc truyền config ảnh thật thành metadata P04.

Config ảnh thật được kiểm riêng qua PreprocessingConfig chính thức:
canvas_size=36, content_size=28, foreground_threshold=0.08, invert=auto,
background_method=global, background_noise_floor=0.025. Thiếu khóa, khóa lạ,
giá trị/kiểu sai bị từ chối. Không tự chọn legacy/adaptive hoặc hạ validation.
Hai phép preprocessing khác nhau; adapter là chấp thuận chạy thử chuyển miền,
không chứng minh tương đương hay đạt chất lượng nhận dạng.

## API opt-in cho P06-C
```python
from overlap_digits.e0_adapter import ExperimentalE0Session, GLOBAL_CONFIG
from overlap_digits.inference import InferenceError, predict_request

try:
    session = ExperimentalE0Session.from_e0_checkpoint(
        trusted_checkpoint_path, preprocessing_config=dict(GLOBAL_CONFIG))
except InferenceError as error:
    # UI xóa prediction cũ và hiển thị lỗi nạp.
    raise

response = predict_request(session, real_image, input_mode="real-image")
# Envelope giữ đúng status/prediction/error. Lỗi luôn prediction=None.
provenance = session.experimental_provenance
```

predict_request và prediction giữ nguyên chữ ký/schema đã bàn giao. API cũ,
from_checkpoint, predict_tensor, predict_png và CLI không thay đổi mặc định.
Base InferenceSession vẫn blocked với real-image. Constructor model fixture
không tự bật adapter; phải dùng factory from_e0_checkpoint.
CLI chưa bổ sung cờ thử nghiệm; gọi API Python như trên.

provenance là bản sao riêng: experimental/domain_shift, checkpoint_sha256,
epoch/code_commit/run_id, checkpoint_preprocessing, inference_preprocessing,
quality_acceptance=False. Không chèn khóa vào prediction hoặc checkpoint.
Điểm capsule không phải xác suất hoặc confidence đã hiệu chuẩn.

## Phụ thuộc P06-A và môi trường kiểm thử
Branch P06-B hiện chưa chứa overlap_digits.preprocessing. Adapter import lazy
và trả InferenceError rõ khi thiếu P06-A. Không copy/reimplement preprocessing.
Sản phẩm tích hợp cần cung cấp module P06-A chính thức trong cùng package;
không chỉ thêm hai checkout vào PYTHONPATH vì package thường sẽ che nhau.

Harness output/e0-adapter-20261201-01/run_checks.py mở rộng __path__ chỉ trong
process kiểm thử tới worktree P06B_integration_20261201, sau khi kiểm nội dung
preprocessing.py với Git blob b45dd19c3c4b9058b4b3acc86acb5d486aef73d1,
SHA256 1edcade0fd1ece2f91a61644b56f353f462f42e63d9c15e94d1e656501ad0214.
Đây là cấu hình môi trường kiểm thử cách ly, không sửa package hoặc Git branch.
Không tuyên bố checkout P06-B riêng đã tự đủ dependency P06-A.

Chưa có bytes JSON global gốc để đối chiếu hash phát hành; chỉ xác minh
đúng các giá trị config đã được duyệt và API P06-A.

## Kiểm chứng và giới hạn
Tests unit dùng binary nhỏ chưa huấn luyện, patch identity riêng của fixture
để đi xuyên loader P04 thật. Không dùng fixture làm evidence E0.
Kiểm tích hợp riêng dùng binary E0 thật và sáu dạng input MOCK qua API P06-A
thật. Không được gọi đó là smoke real-dev hay báo accuracy trên ảnh thật.

Smoke real-dev: BLOCKED nếu chưa có manifest/split lock real-dev và ảnh tương
ứng. Không dùng AnhChuVietTay hoặc held-out test để thay thế.
Cần bàn giao root dữ liệu, manifest dev, lock/config/provenance chính thức.
Không chạy training E0 hay chỉnh preprocessing để cải thiện prediction.
