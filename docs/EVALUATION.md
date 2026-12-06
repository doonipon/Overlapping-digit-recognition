# Đánh giá và nghiệm thu project chính

Chỉ đánh giá CapsNet; chưa thực hiện so sánh phương pháp.

## 1. Kiểm tra triển khai

- Mapping đủ 65 lớp và round-trip đúng: `[3]` khác `[3,3]`, `[8,3]` cùng lớp `[3,8]`; `digit_count` bằng độ dài `labels`. Khi suy luận, giải mã số lượng từ `pred_class_id`, không từ nhãn thật.
- Ảnh nguồn/nhóm nguồn không giao qua train, validation và test, kể cả khi một nguồn được dùng cho cả mẫu đơn và mẫu đôi trong cùng split.
- Tensor đúng shape đã khóa sau pilot và dải giá trị; forward, loss, gradient hữu hạn.
- Kiểm tra CapsNet học được tập nhỏ cố định trước khi chạy dài. Đây là kiểm tra lỗi, không thay đánh giá tổng quát hóa.
- Checkpoint best/last chứa mapping version, input size, preprocessing và thông tin huấn luyện theo [ARCHITECTURE.md](ARCHITECTURE.md); tải lại được, thử resume sau khi ngắt phiên Colab.

## 2. Huấn luyện

Pilot đề xuất: Adam, lr 1e-3, batch 32 nếu đủ RAM, tối đa 20 epoch, early stopping patience 4 theo validation all-label accuracy. Điều chỉnh theo benchmark và synthetic validation, ghi mọi thay đổi. Không dùng synthetic test hoặc real-test để chọn checkpoint, cấu hình hay tỷ lệ dữ liệu. Real-dev chỉ dùng để chốt tiền xử lý ảnh thật.

Lưu seed, config, phiên bản môi trường, commit, manifest hash, thiết bị và lịch sử loss/accuracy. Khóa cấu hình trước đánh giá test cuối. Nếu đủ thời gian chạy lại seed 17/29/43; nếu chỉ một seed thì ghi rõ, ưu tiên hoàn thành demo và báo cáo.

## 3. Kết quả

- Chính: **độ chính xác toàn bộ nhãn của ảnh** (`all-label accuracy`). Đúng khi độ dài và mọi giá trị của danh sách chuẩn hóa khớp: `[3]` so với `[3,3]` sai; `[8,3]` so với `[3,8]` đúng.
- Phụ: **độ chính xác số lượng chữ số**, đúng khi độ dài danh sách giải mã từ `pred_class_id` bằng `digit_count` thật. Nhãn thật chỉ dùng để chấm điểm, không quyết định số nhãn xuất ra. Không dùng chỉ số số chữ số đúng chia cố định cho 2.
- Báo riêng synthetic test và real-test; trong mỗi nguồn tách một số, hai số khác nhau, hai số giống nhau. Mức chồng theo [DATA.md](DATA.md) chỉ báo cho mẫu đôi; ghi N từng nhóm và hạn chế khi ít mẫu.
- Prediction CSV theo [ARCHITECTURE.md](ARCHITECTURE.md): `run_id,sample_id,true_class_id,pred_class_id,inference_ms,status`; đủ mọi mẫu. Dòng `status=error` giữ trong mẫu số và tính sai cho cả hai metric. Khi có dự đoán, giải mã nhãn và số lượng từ `pred_class_id` theo mapping lưu trong checkpoint/config.
- Lưu ít nhất 20 ảnh lỗi nếu đủ, kèm nhãn thật/dự đoán và nhóm dữ liệu, chọn theo quy tắc cố định.
- Ghi thời gian suy luận, thiết bị và batch; chuẩn bị CPU inference bằng checkpoint để dự phòng Colab.

| Nguồn | Nhóm | N | All-label accuracy | Digit-count accuracy |
| --- | --- | --- | --- | --- |
| Synthetic test | Một số | Chưa chạy | — | — |
| Synthetic test | Hai số khác nhau | Chưa chạy | — | — |
| Synthetic test | Hai số giống nhau | Chưa chạy | — | — |
| Real-test | Một số | Chưa chạy | — | — |
| Real-test | Hai số khác nhau | Chưa chạy | — | — |
| Real-test | Hai số giống nhau | Chưa chạy | — | — |

Không cam kết accuracy tùy ý trước pilot. Báo cáo cả kết quả thấp và lỗi còn tồn tại. Nếu sửa bug sau test, ghi nguyên nhân và chạy lại đánh giá chịu ảnh hưởng.

### Khung Prediction CSV/report P05-B

`overlap_digits.predictions` giữ nguyên sáu cột Prediction CSV v1 đã khóa ở
[P01_ACCEPTANCE.md](P01_ACCEPTANCE.md). Không thêm diagnostics hoặc scores vào CSV.

- `load_evaluation_manifest(path, expected_sha256=..., dataset_version=..., split=...)`
  đối chiếu hash **bytes chính xác** với hash đã khóa từ run/config/checkpoint, kiểm tra
  phiên bản, split, schema, nhãn và sample_id duy nhất. Không lấy hash file vừa đọc
  rồi coi đó là bằng chứng tập test đã khóa từ trước. Mặc định chỉ nhận `verified`;
  `allow_pending=True` chỉ phục vụ smoke/mock có ghi rõ, không nghiệm thu dữ liệu.
- `collect_predictions(manifest, run_id=..., predict_one=...)`: adapter chỉ nhận
  `(sample_id, image_path)` và trả Python `int` class ID 0–64. Adapter bên ngoài chịu
  trách nhiệm load ảnh/tái tạo synthetic nếu image_path=null, preprocessing, checkpoint
  và mapping đúng run; không truyền nhãn thật vào inference. Chưa có checkpoint thật
  thì dùng adapter mock ghi rõ trong report. Không có mock mặc định trong code sản phẩm.
- Callback lỗi hoặc trả class ID sai vẫn tạo dòng `status=error`, dự đoán null;
  diagnostics riêng chỉ chứa sample_id và exception type. `inference_ms` là wall time
  callback, gồm load/preprocessing nếu callback thực hiện chúng; không gọi đây là
  benchmark riêng model. Adapter GPU phải tự đồng bộ trước khi trả kết quả.
- `write_prediction_csv` và `read_prediction_csv` kiểm tra đúng header, run_id,
  nhãn thật và **đúng tập sample_id** của manifest: không thiếu, thừa, trùng hoặc bỏ
  dòng error. Writer không ghi đè file cũ. Xuất một run mỗi CSV; join theo sample_id,
  không dựa vào thứ tự dòng. Các phiên bản dataset khác nhau không trộn vào một run.
- `build_group_report` trong `overlap_digits.prediction_report` tạo đủ sáu nhóm
  synthetic/real × single/double_diff/double_same, ghi N và error_count. Mặc định
  gọi trực tiếp `all_label_accuracy` và `digit_count_accuracy` từ P05-A qua adapter
  `p05a_metrics`; provider được ghi trong report. Dòng error vẫn nằm trong mẫu số
  và tính sai cho cả hai metric. Nhóm N=0 giữ accuracy null và trạng thái empty,
  không gọi metric với batch rỗng.
- Có thể truyền `metrics_fn(rows)` cùng tên/phiên bản `metrics_provider` để kiểm thử
  adapter khác; callback nhận đủ dòng, kể cả error. N phải bằng số dòng; validator
  từ chối accuracy vượt tỷ lệ các dòng không lỗi xử lý trong nhóm. P05-B không tự
  triển khai công thức metrics thay P05-A. Tests tích hợp dùng dữ liệu MOCK tính
  tay: mỗi nhóm có một đúng, một sai nhãn nhưng đúng số chữ số và một error,
  nên N=3, all-label=1/3 và digit-count=2/3; nhóm toàn error cho cả hai accuracy=0.
- Report ghi run_id, manifest_sha256, dataset_version, split, checkpoint_ref, provider
  và mode. Mock bắt buộc gọi `mock=True`; report thực yêu cầu checkpoint_ref và nhãn
  verified. Checkpoint_ref là tham chiếu provenance, **không có nghĩa checkpoint đã
  được tải/kiểm chứng**; khung này không thay checkpoint loader của P04/P06.
- `select_errors` chọn tối đa 20 lỗi mặc định theo **sample_id tăng dần kiểu chuỗi**,
  kể cả processing errors, không lựa ảnh theo kết quả có lợi. Có total_errors và
  quy tắc chọn; `limit` phải được ghi khi thay đổi. `export_error_images` chép nguyên
  ảnh và tạo index.json có nhãn thật/dự đoán, domain, nhóm và overlap_bin. Ảnh thiếu
  hoặc không đọc được vẫn giữ record unavailable; không giả tạo ảnh thay thế.
  Output dùng thư mục mới, không ghi đè. Synthetic không có PNG cần adapter tái tạo
  riêng trước khi bàn giao ảnh lỗi; chưa có adapter này trong khung CSV/report.

Chạy tests từ root repository trong PowerShell (môi trường đã có NumPy/Pillow/PyTorch):

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_predictions.py -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Fixtures trong `tests/test_predictions.py` đều là **MOCK**, bao gồm ảnh xám kiểm thử
và kết quả kỳ vọng tính tay; tests mặc định gọi metrics P05-A thật. Không phải
bằng chứng train, checkpoint hoặc accuracy thật.
Khung không chọn checkpoint/config theo test. Metrics P05-A đã tích hợp; vẫn cần
checkpoint P04, adapter inference, tập synthetic/real đã khóa và phân tích ảnh lỗi
của các thành viên để nghiệm thu P05-B.

Ảnh hoặc mask tách riêng không thuộc đầu ra của mô hình chính, nên không tính IoU/SSIM cho bản này. Nếu phạm vi đổi sang phân tách ảnh, cần thu thập nhãn ảnh/mask chuẩn và chốt metric riêng trước khi triển khai. Các phép so sánh phương pháp được hoãn.

## 4. Điều kiện hoàn thành

1. Dữ liệu tái tạo được, kiểm tra nhãn và tránh rò rỉ pass.
2. CapsNet được huấn luyện thực sự, có checkpoint/config/lịch sử.
3. Có test cố định, bảng kết quả và phân tích lỗi.
4. Notebook hoặc CLI nhận ảnh mới, áp dụng đúng preprocessing và mapping trong checkpoint/config, trả danh sách một hoặc hai nhãn; kiểm tra giải mã và metric cho `[3]`, `[3,3]`, `[3,8]` và lỗi dự đoán sai số lượng. Demo nêu giới hạn ảnh từ ba số trở lên nhưng không tuyên bố tự từ chối chúng.
5. Người khác làm theo README và chạy lại demo được bằng checkpoint ngoài Git.
6. Báo cáo giải thích cải biên 65 lớp, giới hạn không xuất ảnh tách riêng và khó phân biệt mẫu đơn với hai số giống nhau chồng gần hoàn toàn; chưa đưa kết luận tốt hơn phương pháp khác.

## Bản đánh giá cuối

Xem [kết quả E0/E1/E2](evidence/final/evaluation/REPORT.md), [Prediction CSV và manifest](evidence/final/README.md) và [hình minh họa](evidence/final/report_figures/). Các lần đánh giá baseline dùng CPU FP32, argmax trên 65 lớp. Bản cuối có 12 CSV và 19.950 dòng, toàn bộ được đối chiếu lại với manifest. Các giới hạn trước đây ở phần khung triển khai là lịch sử của giai đoạn đó.
