# Kiến trúc hệ thống nhận dạng một hoặc hai chữ số

Kiến trúc CapsNet 65 lớp cải biên cho ảnh chữ số viết tay đơn và đôi.

Đầu vào theo [quyết định P01](P01_ACCEPTANCE.md): ảnh xám 36×36, một kênh, tensor PyTorch `N×1×36×36`. Kích thước batch thay đổi theo cấu hình.

## 1. Mục tiêu và ranh giới

Đầu vào là ảnh có một hoặc hai chữ số viết tay; nếu có hai số, chúng có thể đứng riêng, chạm nét hoặc chồng lên nhau. Đầu ra là danh sách `labels` dài 1 hoặc 2, gồm số 0–9; danh sách hai phần tử được sắp tăng dần và giữ số lặp. `[3]` khác `[3,3]`, còn `[3,8]` và `[8,3]` cùng một lớp. Chỉ số chính là độ chính xác toàn bộ nhãn của ảnh.

Ảnh có từ ba chữ số trở lên nằm ngoài phạm vi. Mô hình không có chức năng tự xác minh hoặc từ chối ảnh ngoài phạm vi; demo chỉ nêu rõ giới hạn đầu vào. Bản chính không xuất ảnh hoặc mặt nạ chữ số tách riêng. Nếu yêu cầu đầu ra thay đổi, cần điều chỉnh kiến trúc, nhãn dữ liệu, tiêu chí đánh giá và kế hoạch.

## 2. Luồng tổng thể

```mermaid
flowchart TD
    A[MNIST gốc] --> B[Chia theo ảnh nguồn]
    B --> C["Tạo ảnh đơn và đôi, lưu manifest"]
    R[Ảnh vẽ/chụp thực tế] --> Q[Hai người kiểm tra nhãn và nhóm nguồn]
    Q --> P[Tiền xử lý cố định]
    C --> P
    P --> D[Dataset chung]
    D --> CAP[CapsNet 65 capsule lớp]
    CAP --> E[Dự đoán theo sample_id]
    E --> F[Độ chính xác toàn bộ nhãn, số lượng và phân tích lỗi]
    F --> G[Báo cáo, biểu đồ, demo]
```

Huấn luyện chỉ dùng train; chọn checkpoint và cấu hình bằng validation; test chỉ dùng đánh giá cuối. Phần so sánh với các phương pháp khác được hoãn; đánh giá hiện tại tập trung kiểm tra CapsNet và chất lượng dự đoán.

## 3. Quyết định về mô hình

### CapsNet 65 lớp

```text
Ảnh 1×36×36 (cấu hình pilot)
 -> Conv(1,64,k=9,s=1) + ReLU                 : 64×28×28
 -> Conv(64,64,k=9,s=2)                      : 64×10×10
 -> nhóm 64 kênh thành 8 capsule/vị trí + squash : 800×8
 -> vote + dynamic routing                  : 65×16
 -> độ dài mỗi capsule                     : 65 scores
 -> argmax -> giải mã class_id             : [a] hoặc [a,b]
```

Mỗi capsule cuối đại diện một lớp nhãn hoàn chỉnh, gồm 10 lớp đơn và 55 lớp đôi; capsule của cặp không đại diện riêng một chữ số. Với cấu hình pilot 36×36 và convolution không padding: `floor((36−9)/1)+1=28`, rồi `floor((28−9)/2)+1=10`. Tensor `64×10×10` được nhóm 8 kênh mỗi vector, tạo `10×10×8=800` capsule con 8 chiều. Ma trận biến đổi độc lập theo capsule con/lớp cha có shape `800×65×8×16` (6.656.000 trọng số, khoảng 26,6 MB ở float32). Tensor vote sau biến đổi có shape `batch×800×65×16`; với batch 32 là 26.624.000 số float (khoảng 106,5 MB ở float32). Các ước lượng này chưa tính activation khác, routing logits, gradient, trạng thái optimizer hoặc overhead. Phải đo bộ nhớ trên Colab, giảm batch trước khi thay kiến trúc. Số kênh trên là cấu hình khởi đầu nhỏ do nhóm đề xuất, không phải kiến trúc nguyên bản trong bài báo.

- Coupling logits có shape `batch×800×65`; Softmax theo trục 65 capsule cha (`dim=-1`) cho từng capsule con, không theo batch hoặc 800 capsule con. Logits routing khởi tạo bằng 0 trong từng forward; không mang trạng thái qua batch.
- Số vòng routing: 3 cho bản chính; 1 vòng là phép kiểm tra đóng góp của routing nếu đủ thời gian.
- Loss khởi đầu: margin loss với one-hot 65 lớp, `m+=0.9`, `m-=0.1`, `lambda=0.5`. Với vector capsule đầu ra `v_k` và nhãn one-hot `T_k`: `L_k = T_k·max(0,m+−||v_k||)^2 + lambda·(1−T_k)·max(0,||v_k||−m−)^2`; tổng 65 lớp cho mỗi ảnh rồi trung bình theo batch. Squash và norm dùng epsilon để tránh chia 0/NaN.
- `class_id` 0–9 tương ứng `[0]`–`[9]`; ID 10–64 tương ứng 55 cặp `(a,b)` với `0≤a≤b≤9`, theo thứ tự từ điển: `(0,0),(0,1),...,(0,9),(1,1),...,(9,9)`. `labels` là danh sách nhãn chuẩn hóa; `digit_count=len(labels)`. Kiểm tra encode/decode hai chiều cho đủ 65 lớp; khi suy luận, chỉ dùng `class_id` dự đoán để giải mã số lượng, không dùng nhãn thật.
- Bản chính không có decoder. Vì vậy không đánh giá hoặc tuyên bố chất lượng tái tạo hai số.
- Độ dài capsule là điểm số để xếp hạng, không gọi là xác suất đã hiệu chỉnh hoặc độ tin cậy chắc chắn.

Lý do chọn: giữ PrimaryCaps và routing để nghiên cứu CapsNet, đồng thời biểu diễn ảnh đơn, cặp lặp và cặp khác nhãn trong một đầu ra phân loại. Thiết kế học 65 lớp tổ hợp, không trực tiếp kiểm nghiệm khả năng phân tách từng đối tượng của CapsNet gốc. Ảnh một số và cặp số giống nhau chồng gần hoàn toàn có thể khó hoặc không thể phân biệt chỉ từ điểm ảnh; không cam kết dự đoán đúng số lượng trong mọi trường hợp.

Không dùng CapsNet 10 capsule + top-2 làm đầu ra chính: cách đó không phân biệt `[3]` với `[3,3]` và không biểu diễn cặp lặp bằng hai lần xuất hiện. Thử nghiệm đối chứng 10 lớp hoặc 45 cặp được hoãn.

### Phạm vi triển khai hiện tại

Chỉ triển khai CapsNet 65 lớp với Softmax routing. CNN, ICA/PCA, Max-Min và các ablation để sau khi project chính hoàn thành; không đưa vào kế hoạch hoặc phụ thuộc hiện tại.

## 4. Các thành phần và giao diện

| Thành phần | Hợp đồng đầu vào/đầu ra | Trách nhiệm |
| --- | --- | --- |
| `labels` | labels ↔ class_id 0..64; digit_count 1 hoặc 2 | Chuẩn hóa, round-trip, giữ số lặp và số lượng |
| `data` | manifest + config -> image, class_id, digit_count, sample_id | Không tự đổi split, dùng cùng quy trình canvas và tiền xử lý |
| `models` | batch tensor -> 65 capsule 16 chiều và 65 độ dài | Margin loss dùng độ dài; không gọi độ dài là logits/xác suất |
| `train` | config + train/val -> checkpoint + lịch sử | Chọn best bằng validation all-label accuracy |
| `evaluate` | dự đoán + manifest -> metrics, ảnh lỗi | Đánh giá CapsNet trên cùng manifest và quy tắc metric |
| `predict` | ảnh + checkpoint/config -> danh sách 1 hoặc 2 nhãn | Áp dụng đúng tiền xử lý lúc train; không tự từ chối ảnh ngoài phạm vi |

Định dạng CSV đánh giá tối thiểu: `run_id,sample_id,true_class_id,pred_class_id,inference_ms,status`, với `status=ok` hoặc `status=error`. Khi lỗi chạy, `pred_class_id=null`, `inference_ms` có thể null; vẫn ghi một dòng cho mẫu đó và tính là sai ở các metric, không loại khỏi mẫu số. `true_class_id` chỉ có trong dữ liệu đánh giá, không truyền vào `predict` khi suy luận ảnh mới. `status=error` chỉ phản ánh lỗi xử lý, không phải chức năng phát hiện ảnh ngoài phạm vi. Điểm số 65 lớp lưu file riêng nếu cần; không ép độ dài capsule thành logits cho cross-entropy.

[Hợp đồng giao diện P01](P01_ACCEPTANCE.md) ghi các kiểu trường và quy tắc liên kết giữa Manifest, checkpoint và prediction CSV.

Checkpoint tối thiểu: `model_state`, `optimizer_state`, `epoch`, `best_val_all_label_accuracy`, `seed`, `config`, `manifest_hash`, `class_mapping_version`, `input_size`, cấu hình preprocessing và mã phiên bản/commit. Lưu best và last; khi tải để demo phải dùng cùng mapping, kích thước đầu vào và preprocessing đã lưu. Cấu trúc tệp đã được owner chốt trong biên bản P01.

## 5. Cấu trúc repo dự kiến

Hiện repo có tài liệu, `.gitignore`, `data/raw/`, `data/processed/` với `.gitkeep`, cùng module `src/overlap_digits/labels.py` và `tests/test_labels.py` cho hợp đồng nhãn. Các thành phần mô hình, generator, cấu hình, notebook, kết quả và `pyproject.toml` dưới đây vẫn là **dự kiến**, chưa được tạo hoặc triển khai.

```text
configs/             # data, capsnet; phiên bản và seed
src/overlap_digits/
  labels.py
  data/              # MNIST, sinh ảnh, manifest, tiền xử lý
  models/            # capsules, routing
  train.py
  evaluate.py
  predict.py
notebooks/           # Colab mỏng: gọi module và lưu kết quả
tests/               # nhãn, split, data, metric, routing
docs/                # thiết kế và hướng dẫn
reports/             # bảng/biểu đồ/ảnh được chọn, dung lượng nhỏ
data/raw/            # ngoài Git
data/processed/      # ngoài Git
runs/                # checkpoint/log ngoài Git; lưu Drive
pyproject.toml      # khai báo phụ thuộc và cách chạy; sẽ chốt sau pilot Colab
```

Cấu trúc triển khai theo các gói việc. Chốt một môi trường PyTorch + torchvision, NumPy/Pillow, scikit-learn và Matplotlib sau lần chạy Colab đầu. Không tạo backend/server cho bản demo 4 tuần; notebook hoặc CLI nhận ảnh là đủ.

## 6. Vận hành trên Colab và rủi ro

- Kiểm tra CPU/GPU, RAM và thời gian mỗi epoch trong ngày 1–3; khả năng cấp GPU và thời lượng phiên không được bảo đảm. Không lập kế hoạch dựa trên GPU luôn sẵn sàng.
- Lưu checkpoint best/last, optimizer, epoch, seed, config, manifest hash và commit lên Google Drive. Kiểm tra resume một lần trước khi chạy dài.
- Tạo dữ liệu trên ổ cục bộ của phiên, lưu manifest và kết quả cần giữ lên Drive; tránh đọc từng ảnh nhỏ từ Drive trong vòng lặp huấn luyện.
- Nếu thiếu tài nguyên: giảm batch, dùng cache/on-the-fly tái lập, giảm số mẫu train theo phiên bản đã ghi rõ; ghi rõ thay đổi. Giữ test đã khóa để đánh giá cuối.
- Nếu CapsNet không học ở tuần 2: kiểm tra shape, norm, loss, gradient và khả năng overfit tập nhỏ trước. Giữ kết quả không thuận lợi; không đổi sang CNN rồi vẫn gọi sản phẩm là CapsNet.

## Sản phẩm cuối

`src/overlap_digits/models/` hiện triển khai đầy đủ Conv, PrimaryCaps, DigitCaps 65 lớp và routing. `src/overlap_digits/inference.py` giữ hợp đồng tensor và argmax. `deploy/streamlit-e2e/` gọi pipeline P06-A/B đã chốt. [Kiến trúc triển khai và artifact](DEPLOYMENT.md)
