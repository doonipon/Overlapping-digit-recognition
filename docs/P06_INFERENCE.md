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

# P06-B — API inference CPU và CLI

Trạng thái: **khung inference/tensor + PNG chuẩn P04**. Chưa nghiệm thu demo ảnh thật.
Theo Issue #25; API để P06-C gọi lại. Không có Gradio, API server hoặc training.

## Phụ thuộc và chạy từ đầu

Chạy từ thư mục gốc checkout P06-B, không chạy từ repo P03 cũ.
Dùng môi trường Python riêng của reviewer. Cần các dependencies dự án: PyTorch,
NumPy và Pillow; không thêm dependency P06-B mới. Nếu tạo môi trường mới:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch numpy pillow
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -B -m overlap_digits.predict --help
```

Đặt checkpoint P04 tin cậy ngoài Git, ví dụ đường dẫn riêng của bạn.
CLI không tải checkpoint tự động, không sửa metadata và không chọn checkpoint
theo test. Không dùng checkpoint từ nguồn lạ, dù loader dùng weights_only=True.

```powershell
$env:PYTHONPATH = "$PWD\src"
python -B -m overlap_digits.predict --image "C:\du-lieu\prepared.png" --checkpoint "C:\checkpoints\best.pt" --input-mode p04-png
```

Đây là đường dẫn minh họa, phải thay bằng file thực. prepared.png phải là PNG
xám mode L, đúng 36×36, một frame, đã theo quy ước nền tối/nét sáng P04.
CLI chỉ chia uint8 cho 255, thêm chiều batch/kênh. Không tự đảo màu,
crop, resize, pad, hiệu chỉnh EXIF hoặc biến RGB thành xám.
Ảnh đồng màu (kể cả đen/trắng hoàn toàn) bị từ chối như đầu vào trống;
điều đó không phải cơ chế phát hiện ảnh có từ ba chữ số.

Có thể thêm --config "<json>" để đối chiếu chính xác object checkpoint['config'].
Đối với pilot P04, object này chứa pilot, source_hashes, registry fingerprint
và các trường provenance khác; **không chỉ là configs/p04_pilot_v1.json**.
Không truyền file execution config hoặc config PR #28 vào tùy chọn này.
Nếu không truyền --config, checkpoint là nguồn config; mapping/input/preprocessing
vẫn phải khớp các giá trị cố định được hỗ trợ. Không có tùy chọn bỏ qua validation.

Thành công: exit 0 và một object JSON trên stdout:
class_id, labels (list[int]), capsule_score, scores (65 giá trị), run_id, input_mode.
labels là một hoặc hai số, sắp tăng và giữ số lặp: [3] khác [3,3];
[3,8] và [8,3] cùng class. Argmax hòa chọn ID nhỏ nhất.
Điểm capsule dùng xếp hạng, **không phải logits/xác suất/confidence %**.
Không có ground truth trong API demo. Không suy ra accuracy từ một prediction.

Lỗi tham số/ảnh/checkpoint thông thường: exit 2, thông báo trên stderr,
không in prediction thành công hoặc traceback. Ví dụ: thiếu/hỏng file,
RGB/JPEG/sai size, pixel NaN/Inf/ngoài [0,1], metadata hoặc state_dict sai.
Lỗi runtime model cũng trả lỗi CLI; lỗi lập trình ngoài hợp đồng không được
che thành prediction giả.

## API dùng lại

```python
from overlap_digits.inference import InferenceSession, read_p04_png

session = InferenceSession.from_checkpoint("/duong-dan-tin-cay/best.pt")
image = read_p04_png("/duong-dan/prepared.png")
result = session.predict_tensor(image)
# Hoặc: result = session.predict_png("/duong-dan/prepared.png")
labels = result["labels"]
```

- from_checkpoint(path, config_path=None) tạo CapsNet thật; tái dùng
  training.checkpoint.load_model_for_inference, weights_only=True,
  map_location="cpu", load_state_dict strict mặc định, eval().
- Mapping duy nhất: 62a73751767c026b6b163226072d9e9fa7381a13.
- input_size: [1,36,36].
- preprocessing bắt buộc: {"version":"p04-png-v1","scale":"uint8/255"}.
- predict_tensor nhận duy nhất torch.Tensor CPU float32 [1,1,36,36], hữu hạn,
  [0,1], không đồng màu. Không ngầm chuyển tensor của người gọi.
- Mỗi lần predict đặt eval và dùng torch.inference_mode(), không cập nhật weights.
- Output model phải là float32 CPU hữu hạn [1,65,16]; dùng capsule_lengths
  chính thức, argmax và decode_class_id chính thức. Không viết mapping khác.
- predict_tensor/predict_png trả dict chứa class_id, labels, capsule_score,
  scores, run_id; CLI thêm input_mode.
- Lỗi đầu vào/metadata/checkpoint: InferenceError (subclass ValueError).
  RuntimeError từ forward có thể đi tới caller API; UI nên hiển thị lỗi và
  không giữ prediction cũ. CLI xử lý RuntimeError thành exit 2.
- Constructor InferenceSession(model) dành cho tensor/tests hoặc tích hợp đã
  kiểm soát. Dùng constructor không chứng minh checkpoint/model đã huấn luyện;
  ứng dụng bình thường dùng from_checkpoint.

## P06-A và blocker tương thích

Cập nhật01/12/2026: PR #28 OPEN, Ready for Review, chưa merge; HEAD
b45dd19c3c4b9058b4b3acc86acb5d486aef73d1.
Config real-v2 đã khóa: canvas36,content28,threshold.08,noise_floor.025,
background_method=global,invert=auto. API chính thức đã được thử cách ly
trên path/PIL/NumPy/Tensor MOCK; shape/range PASS. Loader strict thực tế
từ chối metadata real-v2 với checkpoint E0 p04-png-v1.

Vì vậy --input-mode real-image hiện trả BLOCKED/exit2, không phải do cấu hình
real-dev chưa chốt. Chưa có quyết định hợp đồng semantic P04–P06 và checkpoint
chính thức. Không copy P06-A, không merge/cherry-pick hoặc sửa metadata/loader.
Đã thêm predict_request cho P06-C: status/prediction/error, mọi lỗi hoặc
blocked trả prediction=None. Các API cũ giữ nguyên.
Xem [bàn giao P06-C](P06C_INFERENCE_HANDOFF.md) cho contract và đề xuất cần duyệt.
Ảnh ≥3 chữ số ngoài phạm vi, không có cơ chế tự phát hiện/từ chối; không tách ảnh.

## Kiểm thử và evidence

```powershell
$env:PYTHONPATH = "$PWD\src"
python -B -m unittest discover -s tests -p "test_inference.py" -v
python -B -m unittest discover -s tests -p "test_training_checkpoint.py" -v
python -B -m unittest discover -s tests -p "test_*.py" -v
```

Unit tests dùng model giả có đầu ra kiểm soát và file PNG tổng hợp.
Có test dùng CapsNet kiến trúc thật + checkpoint fixture **chưa train** để
kiểm tra round-trip weights/forward. Không dùng chúng làm evidence accuracy.

Test tùy chọn checkpoint đã train thật:
```powershell
$env:P06B_CHECKPOINT = "C:\checkpoints\best.pt"
# Tùy chọn: PNG chuẩn P04; bỏ qua thì dùng tensor fixture được đánh dấu.
$env:P06B_IMAGE = "C:\du-lieu\prepared.png"
python -B -m unittest discover -s tests -p "test_inference.py" -v
```

Không có P06B_CHECKPOINT → test thật SKIP rõ lý do. Đường dẫn đã chỉ định
nhưng file lỗi → FAIL, không tự SKIP. Test này kiểm binary/forward CPU;
không đủ thay thế bộ ảnh thật ba nhóm có nhãn kiểm tra chéo hoặc nghiệm thu demo.

Xem docs/evidence/p06b/README.md cho kết quả thực chạy, nguồn evidence và
những mục còn chờ. Checkpoint/dataset/ảnh cá nhân không đưa vào Git.

## Checklist Issue #25

Đã triển khai: API CPU, CLI PNG chuẩn P04, nạp checkpoint có validation,
decode đơn/đôi giữ lặp, xử lý lỗi, tests, hướng dẫn và evidence kiểm thử.
Đang chờ: quyết định semantic compatibility P04–real-v2 và tích hợp dependency P06-A, checkpoint chính thức được nhóm chọn, ảnh thật được cấp quyền, evidence end-to-end,
reviewer doonipon chạy lại, phê duyệt PR/merge riêng.
Không đánh dấu Issue hoàn tất và không thay checklist trên GitHub.

## Entry point sản phẩm

CLI và API E0 ở trên là hợp đồng P06-B gốc. Ứng dụng E2 dùng CPU FP32, config real-v2 đã khóa và cùng `predict_request` chế độ tensor. [Chạy local và cấu hình Cloud](DEPLOYMENT.md)
