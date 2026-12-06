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

> **Cập nhật sau CPU smoke real-dev (01/12/2026):** E0 epoch 5 + P06-A global đã chạy thành công 100/100 ảnh QA/PH, 0 lỗi, exit 0, khoảng 3,25 giây. All-label 40/100 và digit-count 71/100 chỉ là số liệu mô tả real-dev, không phải accuracy nghiệm thu. 212/212 regression PASS được kế thừa từ lượt adapter, không chạy lại trong smoke. Artifact chính thức đã khớp checksum; không đọc/inference TH. Xem [P06B_E0_ADAPTER.md](P06B_E0_ADAPTER.md) và output/real-dev-smoke-20261201-02/. Nội dung baseline dưới đây giữ làm lịch sử; session cơ sở/CLI vẫn chặn real-image, session E0 opt-in mới được bật.

> Cập nhật adapter thử nghiệm E0 ngày 01/12/2026: xem [P06B_E0_ADAPTER.md](P06B_E0_ADAPTER.md). Nội dung dưới đây giữ nguyên như baseline bàn giao trước adapter; blocker của session mặc định vẫn giữ nguyên.

# P06-B → P06-C — Bàn giao ngày 01/12/2026

Trạng thái: **PARTIAL**. Tensor/PNG P04 và checkpoint E0 thật đã được kiểm thử.
Ảnh thật real-v2 **BLOCKED về hợp đồng semantic preprocessing**.
Không triển khai Gradio trong gói này, không chọn E0 làm checkpoint chính thức.

## API dùng ngay
Giữ nguyên InferenceSession.from_checkpoint, predict_tensor, predict_png và read_p04_png.
Thêm adapter backward-compatible:
```python
from overlap_digits.inference import InferenceSession, InferenceError, predict_request

# Dùng đường dẫn checkpoint tin cậy đã được nhóm chỉ định, ngoài Git.
session = InferenceSession.from_checkpoint("/checkpoint/best.pt")
response = predict_request(session, "/images/prepared.png", input_mode="p04-png")
prediction = response["prediction"]  # Luôn None nếu request lỗi/blocked.
if response["status"] != "ok":
    message = response["error"]["message"]
else:
    labels = prediction["labels"]
```

from_checkpoint có thể raise InferenceError khi thiếu/hỏng file hoặc metadata
không tương thích. Caller cần bắt lỗi ở bước nạp và xóa cả prediction cũ.
Không dùng constructor model giả làm evidence checkpoint đã train.

predict_request trả đúng ba khóa:
- status: ok / error / blocked.
- prediction: dict khi ok; luôn None khi error/blocked.
- error: None khi ok; dict code/message khi error/blocked.

prediction giữ contract cũ: class_id int0..64; labels list[int] dài1/2,
scores list65; capsule_score độ dài capsule thắng; run_id chuỗi.
Điểm không phải xác suất hay confidence %. [6,6] giữ lặp; thứ tự cặp được
chuẩn hóa theo mapping chính thức. Không xuất ảnh tách riêng.

input_mode:
- p04-png: str/Path tới PNG mode L,36×36, một frame, nền tối/nét sáng đã đạt
  quy ước P04; không tự xử lý ảnh raw.
- tensor: CPU float32 [1,1,36,36], hữu hạn trong[0,1], không đồng màu;
  caller chịu trách nhiệm tensor đã có semantic P04.
- real-image: hiện luôn status=blocked, error.code=preprocessing_compatibility,
  prediction=None trước I/O/model. Raw input dự kiến theo P06-A gồm path/PIL/
  NumPy/Tensor, nhưng KHÔNG được bàn giao như inference raw đã hoạt động.

Các lỗi khác: invalid_input_mode hoặc inference_failed. Adapter không giữ state
prediction, không trả lại kết quả request trước. Phiên model có thể dùng lại;
UI phải gán lại output từ response hiện tại, kể cả None.

## Callback cho UI, không viết lại inference
Ví dụ logic Python để nhóm trưởng dùng trong callback sau này:
```python
def handle_prepared_image(session, image_path):
    response = predict_request(session, image_path, input_mode="p04-png")
    if response["status"] != "ok":
        return None, response["error"]["message"]
    return response["prediction"]["labels"], "Điểm capsule chưa hiệu chuẩn"
```
Không cần sao chép model/decode/preprocessing vào Gradio. Chưa bật raw-image
inference; có thể phát triển UI bằng mock được ghi nhãn MOCK riêng, không gọi
mock là kết quả nghiệm thu và không đưa qua API như checkpoint thật.
Ảnh ≥3 chữ số ngoài phạm vi; không có cơ chế tự phát hiện/từ chối đáng tin cậy.

## Checkpoint/config
Loader P04 được tái sử dụng nguyên vẹn: weights_only=True, CPU, strict
state_dict mặc định, model.eval(). predict_tensor dùng inference_mode().
Giữ mapping62a73751767c026b6b163226072d9e9fa7381a13, input_size[1,36,36],
preprocessing={"version":"p04-png-v1","scale":"uint8/255"}.

--config tùy chọn phải khớp đúng object checkpoint['config'], không dùng để
ghi đè metadata và không phải JSON real-v2. Không truyền config real-v2 thành
metadata P04. Không sửa checkpoint hoặc loader để làm cho validation qua.

Checkpoint dùng trong lượt này: E0 best epoch5, SHA256
71b96182adb268eb5da52c9b8ac05494f2767a98e9efb4fe10c3a3c194c0a553.
Chỉ dùng cho chẩn đoán loading/CPU trên fixture, không phải quyết định chọn
checkpoint chính thức hoặc đánh giá accuracy ảnh thật.

## P06-A chính thức đã thử
PR28 OPEN/Ready for Review, chưa merge, HEAD
b45dd19c3c4b9058b4b3acc86acb5d486aef73d1.
Worktree riêng tại P06B_integration_20261201. Không copy implementation.
Git blob preprocessing.py SHA256
1edcade0fd1ece2f91a61644b56f353f462f42e63d9c15e94d1e656501ad0214 đã kiểm chứng.

Dùng đúng API PreprocessingConfig/preprocess_image với canvas36,content28,
threshold.08,noise_floor.025,background_method=global,invert=auto.
Đã kiểm sáu kiểu input MOCK qua API thật: path/PIL/NumPy gray/NumPy RGB/
Tensor CHW/Tensor float; float32 [1,36,36] → batch[1,1,36,36], range[0,1],
nền đen và determinism. Năm trường hợp lỗi qua API chính thức đều bị từ chối.

Đây là đối chiếu giá trị config từ prompt/PR và API, không phải đối chiếu
bytes JSON đã phát hành. Chưa có bản JSON global gốc local để tự tính
SHA25608e87cb3f00d3b2694dc888c079bc372f60115986d156dbd4a370dd30a0f9430.

Shape/range PASS. Semantic compatibility BLOCKED: loader thật từ chối
config.to_dict() real-v2 trên E0. Fixture cho thấy P04 /255 và real-v2 không
cho cùng tensor (khác biệt tối đa1.0); không được suy ra hai phép tương đương.

## Đề xuất hợp đồng cần nhóm trưởng quyết định, chưa triển khai
Tách immutable training preprocessing P04 khỏi runtime real-image transform.
Nếu nhóm chấp thuận adapter ngoài model, cần pin rõ checkpoint, P06-A source,
JSON real-v2 nguyên bản/hash và decision ID; xác minh lựa chọn trên real-dev.
Ghi nhận distribution shift, không tuyên bố real-v2 bằng P04 hoặc thay metadata.
Chỉ sau quyết định này mới triển khai đường gọi preprocess_image → tensor → model.
Nhóm có thể chọn phương án khác; P06-B không tự quyết định hợp đồng.
Không dùng real-test TH để chọn config/checkpoint hoặc tinh chỉnh.

## Cài và chạy CPU
Từ gốc P06B_workspace, dùng môi trường Python riêng có torch,numpy,pillow:
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch numpy pillow
$env:PYTHONPATH = "$PWD\src"
python -B -m overlap_digits.predict --image "C:\data\prepared.png" --checkpoint "C:\checkpoints\best.pt" --input-mode p04-png
python -B -m overlap_digits.predict --image "C:\data\raw.png" --checkpoint "C:\checkpoints\best.pt" --input-mode real-image
```
Các đường dẫn minh họa phải thay bằng file thật. Lệnh real-image phải exit2
và thông báo BLOCKED; không phải demo raw đã nghiệm thu.

Tests:
```powershell
$env:PYTHONPATH = "$PWD\src"
$env:P06B_CHECKPOINT = "C:\checkpoints\best.pt"
python -B -m unittest discover -s tests -p "test_inference*.py" -v
python -B -m unittest discover -s tests -p "test_training_checkpoint.py" -v
python -B -m unittest discover -s tests -p "test_*.py" -v
```
Bỏ P06B_CHECKPOINT thì test binary tùy chọn SKIP, không được báo PASS thật.
Kết quả lượt này: baseline17/8/187 PASS; sau sửa26/8/196 PASS, exit0, không SKIP.
P06-A nguyên bản: preprocessing31 và real-data15 PASS, exit0.
Các suite giao nhau, không cộng thành số test độc lập.
Xem docs/evidence/p06b/handoff-20261201/README.md và thư mục evidence mới ngoài Git.

## Bước ngắn nhất để kịp tích hợp
1. Nhóm trưởng chọn checkpoint chính thức và chốt hợp đồng P04–real-v2.
2. Bàn giao JSON real-v2 nguyên bản để kiểm hash; cấp phép tích hợp dependency
   PR28 bằng quy trình riêng. PR28 hiện chưa merge; P06-B cũng chưa commit.
3. Sau duyệt, thêm adapter raw nhỏ và chạy integration trên real-dev được cấp
   quyền; không thay loader/checkpoint, không truy cập real-test để tối ưu.
4. Doonipon nối callback đã có vào P06-C, reviewer chạy lại trước nghiệm thu.

## Giao diện sản phẩm cuối

Handoff lịch sử mô tả Gradio và adapter E0. Ứng dụng được chọn khi bàn giao là [Streamlit E2](DEPLOYMENT.md), vẫn dùng contract P06-A/B. Xem [trạng thái Issue #32](FINAL_STATUS.md).
