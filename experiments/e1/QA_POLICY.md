# E1: Human QA và chính sách lọc đề xuất

Ngày 03/12/2026. **Chưa được duyệt để áp dụng lọc.** Không đổi `max_overlap=0.9`, nhãn, offsets, source hoặc ảnh pilot. Không loại ảnh theo đánh giá AI.

## Cách xem và ghi quyết định

`python -m experiments.e1.qa --data <pilot> --mnist-root <MNIST/raw> --e0-zip <locked ZIP> --output <new-QA-dir>` tạo:

- Contact sheet 1200×1440, 8 ảnh/trang, mỗi ảnh 252×252 nearest-neighbor, sample_id/labels/class/overlap/source ID rõ ràng.
- Detail 1000×600 mỗi mẫu: nguồn MNIST, clean crop, glyph augmentation, từng layer đặt lên canvas, sum_clip chưa noise, PNG thực tế. Resize để xem giữ aspect ratio; ảnh gốc không sửa.
- `metadata.jsonl`: nguyên record, config hash, seed/offset, tham số affine/morphology thực tế suy từ RNG, đường dẫn detail, chẩn đoán số học. Elastic field tái lập từ seed, không lưu một field khác.
- `human_qa.csv`: 240 dòng để trống status/reviewer/time. Điền `readable`, `ambiguous`, `unreadable`, `uncertain`; không thay PNG hash/sample ID. Mọi quyết định cần reviewer và thời điểm; ba trạng thái sau cần lý do. Blank=pending, không tự gán uncertain.
- `qa_summary.json`: thống kê từng class/overlap và toàn bộ, giữ pending trong mẫu số. `analysis.json` là numeric/AI triage, **không phải human sign-off**.

Sau khi điền CSV: `python -m experiments.e1.qa --data <pilot> --reviews <edited-CSV> --output <new-summary.json>`. Công cụ từ chối thiếu/thừa/trùng ID, hash sai, trạng thái hoặc attribution thiếu. Đừng ghi đè file template/evidence cũ; tạo bản CSV có tên phiên riêng. Checksum template ban đầu không còn mô tả bản CSV đã chỉnh, cần hash bản quyết định riêng.

## Phân biệt nguyên nhân

- Raw source đã khó đọc: ghi `source`, không quy lỗi augmentation.
- Raw/clean đọc được nhưng transformed glyph riêng khó đọc: ghi `augmentation`; xem stroke size/area/components/seed. Đây là nhận xét cần người xác nhận, không suy diễn chỉ từ số components.
- Hai glyph riêng rõ, không bị cắt, nhưng layer gần đồng vị trí có ít foreground riêng: placement/occlusion là giả thuyết chính.
- So sánh layer với sum_clip: số pixel tổng >1 đo phần bão hòa. `sum_clip` làm mất phân biệt intensity tại giao nhau, nhưng không tự chứng minh thuật toán sai hoặc nhãn sai. Không đổi blend mode.
- Ảnh sum_clip rõ nhưng final PNG khó: xem contrast/noise. Không quy mọi lỗi high overlap cho augmentation.

`unique_foreground_fraction` và saturation dùng để ưu tiên xem, không làm ngưỡng loại tự động. High overlap có thể đọc được hoặc không; không đồng nhất high với unreadable. Detail không phải counterfactual nhân quả hoàn chỉnh: raw và clean được trình bày riêng, không âm thầm đặt lại chúng để fit cùng offsets.

Nếu clean counterfactual bị gate từ chối (ví dụ source MNIST có nét chạm biên), panel được ghi `clean UNAVAILABLE`, kèm exception gốc trong metadata. Không thay nó bằng ảnh khác, không che lỗi replay của PNG thật. Pilot có 6 trường hợp này; đây không phải 6 mẫu tự động bị loại hoặc bị kết luận sai nhãn.

## Đề xuất lọc sau Human QA

1. Giữ mọi mẫu được người review đánh dấu readable, kể cả high overlap. Không cắt cứng theo ratio mới.
2. Ambiguous/uncertain chuyển hàng chờ review lại cùng source/layer; không đổi nhãn, không tự loại.
3. Unreadable chỉ được quarantine trong **dataset/run mới** sau xác nhận và lý do cụ thể. Ghi ID/hash/quyết định; giữ pilot gốc nguyên trạng. Không sửa schema DATA.md.
4. Nếu cần bù quota, sinh sample ID mới bằng policy/seed/version mới; giữ class và target overlap, bounded rejection, báo thiếu quota nếu không đủ. Không chuyển ảnh sang bin khác để đủ số.
5. So sánh tỉ lệ readable/ambiguous/unreadable/uncertain/pending theo lớp, bin, augmented/clean trước khi chốt policy. Chưa có decision CSV được owner điền nên chưa có tỉ lệ Human QA đạt.

## Benchmark và schema

`python -m experiments.e1.benchmark --mnist-root <MNIST/raw> --e0-zip <locked ZIP> --output <new-dir>` chỉ sinh 240, 480, 960 mẫu, mỗi subset hai lượt. Reset raw-components cache trước mỗi lượt, 1 CPU thread; ghi generation riêng, replay riêng, preflight riêng. Audit nguồn nằm trong generation; không bao gồm PNG disk writes/contact sheets. Thống kê attempts/rejection/time theo class và target overlap, kể cả failure. Hai lượt phải cùng Manifest hash; mọi ảnh được replay. Không sinh 120k.

Dự báo tuyến tính từ subset lớn nhất là ước lượng, không cam kết thời gian/full-quota success. Windows CPU khác Kaggle; prefix lặp lại không phải sáu dataset độc lập. Không lấy max_attempts=256 của pilot làm bằng chứng tất cả 120k sẽ đạt.

Kiểm tra schema notebook bằng `nbformat.validate`, compile từng code cell; cần `nbformat` và `jsonschema` trong môi trường validation (đã cài local, không sửa dependency sản phẩm). Test cố tình làm hỏng output schema phải bị từ chối. Notebook phân phối riêng khỏi source ZIP để tránh hash tự tham chiếu; schema test local PASS, trong code ZIP đơn lẻ test này SKIP có lý do, không báo giả PASS Kaggle.
