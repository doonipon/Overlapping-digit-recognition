# Khảo sát Dữ liệu Chữ số (Issue #3)

## 1. Thông tin bộ dữ liệu
- **Tên bộ dữ liệu:** MNIST Dataset
- **Link tải gốc:** [Kaggle - MNIST Dataset](https://www.kaggle.com/datasets/hojjatk/mnist-dataset)
- **Điều kiện sử dụng:** Miễn phí cho mục đích học tập và nghiên cứu.

## 2. Hướng dẫn tải và cài đặt
Vì bộ dữ liệu lớn, **tuyệt đối không đưa dữ liệu ảnh lên GitHub**. Các thành viên trong nhóm vui lòng làm theo các bước sau để thiết lập trên máy cá nhân:
1. Truy cập link Kaggle trên và tải về toàn bộ các file nén/ubyte.
2. Lưu các file dữ liệu gốc vào thư mục `data/raw/` của dự án.
3. **Cấu trúc thư mục sau khi tải về phải như sau:**
   ```text
   Overlapping-digit-recognition/
   ├── data/
   │   └── raw/
   │       ├── train-images-idx3-ubyte
   │       ├── train-labels-idx1-ubyte
   │       ├── t10k-images-idx3-ubyte
   │       └── t10k-labels-idx1-ubyte
   ```
## 3. Chi tiết Dữ liệu & Ảnh mẫu
- **Số lượng ảnh:** 60.000 ảnh train / 10.000 ảnh test.
- **Loại nhãn:** Các chữ số từ 0 đến 9.
- **Xem ảnh mẫu:** Do dữ liệu gốc lưu dưới định dạng tệp nhị phân (`.ubyte`), không thể xem trực tiếp như file ảnh thông thường. Mình đã chạy code để đọc và hiển thị ảnh mẫu, mọi người xem trực tiếp tại đây:
**[Link Google Colab - Đọc và hiển thị ảnh MNIST](https://colab.research.google.com/drive/1ROudnkPgqXnZ_7V4lYlKWJtoTNR1cXok)**

## 4. Đề xuất cách ghép ảnh và tạo nhãn
- **Hiện trạng:** Bộ dữ liệu rất chuẩn và phổ biến, tuy nhiên đây chỉ là các chữ số đơn lẻ, hoàn toàn chưa có sự chồng chéo.
- **Giải pháp đề xuất:** Nhóm sẽ sử dụng các chữ số đơn lẻ này làm nguồn. Sau đó, viết một đoạn mã Python để bốc ngẫu nhiên 2 chữ số, dịch chuyển tọa độ và chồng pixel lên nhau nhằm tạo ra bộ ảnh chữ số chồng chéo phù hợp với yêu cầu của đề tài. Mã nguồn (script) tạo dữ liệu này sẽ được chia sẻ lên kho lưu trữ sau.Về phần nhãn: Mã nguồn cũng sẽ tự động tạo nhãn kép dạng mảng (ví dụ `[3, 5]`) tương ứng với 2 chữ số gốc đã được ghép đè lên nhau.

## 5. Điểm phù hợp và điểm còn thiếu so với phạm vi đề tài
- **Điểm phù hợp:** 
  - **Dữ liệu sạch và chuẩn:** MNIST đã được gán nhãn chính xác tuyệt đối, ảnh đen trắng (grayscale) kích thước nhỏ (28x28).
  - **Tối ưu tài nguyên:** Giúp nhóm dễ dàng thao tác tính toán ma trận điểm ảnh (pixel) để tạo ảnh ghép, đồng thời thời gian huấn luyện mô hình (training) sẽ rất nhanh, phù hợp với tài nguyên máy tính cá nhân của sinh viên.
- **Điểm còn thiếu:**
  - **Thiếu tính chồng chéo thực tế:** Bộ gốc chỉ là các chữ số đơn lẻ, đứng một mình ở trung tâm bức ảnh.
  - **Thiếu độ nhiễu:** Các chữ số đều đã được chuẩn hóa kích thước và nét chữ khá rõ. Trong thực tế, dữ liệu chữ số chồng chéo có thể bị mờ, kích thước to nhỏ không đều hoặc nét bút khác nhau. Nhóm sẽ cần dùng các kỹ thuật Data Augmentation (xoay, kéo giãn, thêm nhiễu) trong quá trình viết script ghép ảnh để bù đắp điểm thiếu hụt này.
