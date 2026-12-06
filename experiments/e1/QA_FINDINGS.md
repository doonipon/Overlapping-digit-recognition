# E1 review thực thi — 03/12/2026

Baseline Git `74b8c224cbfb15197ee2cd04374e31bd4368a51a`; dữ liệu pilot Manifest SHA `933a285dba7eca7675fe27d71abecf993af236125a0627fb4be26900fbea3175`. Đây là AI inspection và kiểm tra số học, **không phải Human QA**. 240 dòng Human QA vẫn pending; 55 mẫu high. Không sửa ảnh/nhãn, không lọc hoặc đổi max_overlap.

## Mẫu ưu tiên người review

| sample_id | labels / overlap | Bằng chứng layer | Nhận định có giới hạn |
|---|---|---|---|
| e1-train-53-000003 | [5,8], 0,894737 | 8 chỉ còn 10,53% foreground riêng; 5 dày từ 158 lên 345 pixel, stroke filter 3; saturation 31,09% | cả augmentation làm dày và placement che 8; noise không phải khác biệt chính quan sát được |
| e1-train-32-000003 | [2,5], 0,861386 | 2 còn 13,86% riêng; 5 từ 201 lên 426 pixel, scale 1,1223/filter 3; saturation 39,65% | biến đổi độ dày + vị trí gần nhau làm hai glyph khó phân biệt sau sum_clip |
| e1-train-57-000003 | [6,8], 0,794521 | clean, không augmentation; 6 còn 20,55% riêng; saturation 45,45% | khó đọc xuất hiện ngay cả không augmentation: placement/che khuất + cộng clip đủ tạo vấn đề |
| e1-train-17-000003 | [0,7], 0,353846 | cả glyph riêng nhìn thấy; clean counterfactual 7 không khả dụng do source chạm biên | cần người đánh giá sau ghép; không dùng ngưỡng high để tự kết luận unreadable |
| e1-train-36-000003 | [2,9], 0,350649 | clean; layer vẫn truy được cả hai glyph | mẫu sát biên medium/high cần đánh giá độc lập, không tự loại toàn bộ bin |

Ảnh detail được xem trực tiếp ở độ phân giải 1000×600, contact sheet 8 mẫu/trang. Không phát hiện cắt canvas trong 240 replay hợp lệ; điều đó không bảo đảm từng glyph nhận diện được. Sum_clip bão hòa là hành vi theo thiết kế, chưa có bằng chứng implementation sai. Các so sánh này chưa phải ablation nhân quả; không khẳng định morphology là nguyên nhân duy nhất.

Export QA lần đầu dừng do clean counterfactual của source chạm biên. Đã sửa riêng exporter: panel UNAVAILABLE và giữ lý do, không bắt lỗi ở toàn pipeline, không đổi generator gate. Có regression tương ứng. Log lỗi đầu và bản chạy thành công giữ riêng trong evidence.

## Benchmark thực tế, CPU Windows một thread

Mỗi subset hai lượt, reset raw-components cache, cùng seed và config; không chạy CPU job nặng khác do Codex trong lúc đo. Đây không phải máy đo tải nền được kiểm soát hoàn toàn. Nguồn và source audit giống pilot; preflight, generation, replay được tách thời gian.

| Subset | Lượt 1 | Lượt 2 | Reject attempts | Replay |
|---|---:|---:|---:|---:|
| 240 | 16,507s | 14,696s | 87,603% | 240/240 mỗi lượt |
| 480 | 25,193s | 27,638s | 89,001% | 480/480 mỗi lượt |
| 960 | 48,005s | 47,784s | 89,088% | 960/960 mỗi lượt |

Tất cả subset đủ quota và cùng Manifest hash giữa hai lượt. Tổng lượt sinh 3.360 mẫu, nhưng prefix lặp lại: **chỉ 960 sample ID duy nhất**, không phải 3.360 ảnh độc lập. Không sinh 120k.

Lượt 960 cuối: single 80/80, mỗi target pair bin 220/220. Rejection: single 13,04%, none 95,33%, low 90,50%, medium 75,56%, high 71,79%. None P50/P90 attempts 12/54, high 2/8. Class 18 và 16 reject 95,57% / 95,11%; report có toàn bộ 65 lớp. Chi phí tìm none/low lớn hơn high; không quy rejection cao là do high bin.

Ngoại suy tuyến tính từ hai lượt 960: **5.973–6.001 giây (~99,6–100 phút)** để sinh 120k trên CPU này, chưa gồm PNG ghi đĩa, replay, QA hoặc train. Audit nguồn cố định trong generation bị nhân tuyến tính nên dự báo có bias; đây không phải confidence interval hay bảo đảm full quota. Cần xem xét proposal placement sampler hiệu quả hơn trong run khác nếu muốn tối ưu, không thay thuật toán trong lượt review này.

## Kết luận

READY để owner dùng bảng Human QA và review policy; **BLOCKED cho train lớn** tới khi có decision CSV/QA gate, duyệt policy và benchmark GPU. Không có accuracy E1, training, Kaggle hay human sign-off mới. Nguồn EMNIST/writer/license vẫn là giới hạn riêng đã mô tả trong README, không được suy ra PASS từ benchmark MNIST.
