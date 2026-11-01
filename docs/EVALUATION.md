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

Ảnh hoặc mask tách riêng không thuộc đầu ra của mô hình chính, nên không tính IoU/SSIM cho bản này. Nếu phạm vi đổi sang phân tách ảnh, cần thu thập nhãn ảnh/mask chuẩn và chốt metric riêng trước khi triển khai. Các phép so sánh phương pháp được hoãn.

## 4. Điều kiện hoàn thành

1. Dữ liệu tái tạo được, kiểm tra nhãn và tránh rò rỉ pass.
2. CapsNet được huấn luyện thực sự, có checkpoint/config/lịch sử.
3. Có test cố định, bảng kết quả và phân tích lỗi.
4. Notebook hoặc CLI nhận ảnh mới, áp dụng đúng preprocessing và mapping trong checkpoint/config, trả danh sách một hoặc hai nhãn; kiểm tra giải mã và metric cho `[3]`, `[3,3]`, `[3,8]` và lỗi dự đoán sai số lượng. Demo nêu giới hạn ảnh từ ba số trở lên nhưng không tuyên bố tự từ chối chúng.
5. Người khác làm theo README và chạy lại demo được bằng checkpoint ngoài Git.
6. Báo cáo giải thích cải biên 65 lớp, giới hạn không xuất ảnh tách riêng và khó phân biệt mẫu đơn với hai số giống nhau chồng gần hoàn toàn; chưa đưa kết luận tốt hơn phương pháp khác.
