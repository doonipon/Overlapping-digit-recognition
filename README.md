# Nhận diện chữ số viết tay chồng chéo

Overlap_Digits là đề tài môn Nhập môn AI. **CapsNet 65 lớp** nhận một ảnh xám 36×36 và dự đoán một hoặc hai chữ số viết tay. Hai chữ số không xét thứ tự và có thể lặp. Ví dụ, `[3, 8]` tương đương `[8, 3]`, còn `[3]` và `[3, 3]` là hai lớp khác nhau.

**[Mở ứng dụng Streamlit chính thức](https://overlapping-digit-recognition-gvvfdmymyh9ox7ocucnkhk.streamlit.app/)**

![Giao diện Streamlit E2 với chức năng tải ảnh và vẽ trực tiếp](docs/evidence/final/report_figures/streamlit-interface.png)

## Từ dữ liệu đến nhận dạng

1. Chia nguồn MNIST trước khi tạo ảnh synthetic. Generator đặt một hoặc hai chữ số trên canvas, ghép nét và ghi manifest cùng provenance. E1 bổ sung augmentation và cân bằng bốn mức chồng lấn trong mỗi lớp đôi.
2. Conv và PrimaryCaps tạo tensor `[N,800,8]`. Ba vòng dynamic routing tạo DigitCaps `[N,65,16]`. Margin Loss dùng độ dài capsule để huấn luyện. Chọn checkpoint bằng all-label accuracy trên cùng synthetic validation E0.
3. Streamlit nhận ảnh PNG/JPEG hoặc ảnh vẽ trực tiếp. P06-A đưa ảnh về tensor `[N,1,36,36]`. P06-B lấy argmax trên độ dài 65 capsule rồi giải mã nhãn. Suy luận chính thức dùng E2 epoch 25, CPU FP32.

## Kết quả cuối

| Mô hình | Ảnh train | Best epoch | Khác biệt chính |
|---|---:|---:|---|
| E0 | 32.500 | 5 | Synthetic MNIST chuẩn, đường cơ sở |
| E1 | 120.000 | 11 | Dữ liệu mở rộng, augmentation và bốn nhóm chồng lấn cho từng lớp đôi |
| E2 | 120.000 | 25 | Dùng tập train E1, lấy mẫu có trọng số theo nhóm và overlap, đổi lịch learning rate. Hoàn thành 30 epoch |

E2 là tên dùng trong báo cáo của cấu hình gốc `E2-E`, run `e2e-120k-run01`.

| Tập | N | E0 | E1 | E2 |
|---|---:|---:|---:|---:|
| Synthetic validation | 3.250 | 60,98% / 96,28% | 51,05% / 94,55% | 57,35% / 96,89% |
| Real-dev QA/PH | 100 | 40% / 71% | 50% / 76% | 50% / 74% |
| Synthetic test | 3.250 | 60,28% / 95,94% | 48,95% / 94,40% | 54,55% / 96,83% |
| Real-test TH | 50 | 22% / 72% | 34% / 74% | 38% / 74% |

Mỗi ô ghi **đúng toàn nhãn / đúng số lượng chữ số**. E0 có all-label accuracy cao nhất trên synthetic test. E2 đúng toàn nhãn 19/50 ảnh TH, hơn E1 hai ảnh. Mẫu TH thuộc một nhóm người vẽ nên kết quả có phạm vi khái quát hóa hẹp. Hệ thống phù hợp nhất với nét rõ trên nền đơn sắc, tương phản. Ảnh chụp phức tạp hoặc từ ba chữ số trở lên nằm ngoài điều kiện đánh giá. Mô hình luôn chọn trong 65 lớp và không tự nhận biết mọi ảnh ngoài phạm vi.

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `src/overlap_digits/` | CapsNet, mapping, sinh dữ liệu, huấn luyện, tiền xử lý, inference và metrics |
| `configs/`, `notebooks/` | Cấu hình dữ liệu và notebook Colab E0, cùng notebook nghiệm thu các giai đoạn trước |
| `experiments/e1/`, `experiments/e2a/` | Generator E1, huấn luyện Kaggle E1 và release E2 v9.2 |
| `deploy/streamlit-e2e/` | Ứng dụng Streamlit chính thức, canvas và loader artifact Private |
| `scripts/`, `tests/` | Kiểm chứng, tái đánh giá và regression |
| `docs/`, `docs/evidence/final/` | Kiến trúc, dữ liệu, kế hoạch lịch sử và evidence cuối |

## Chạy local

Python 3.12 được dùng để kiểm chứng. Từ thư mục gốc, tạo và kích hoạt môi trường ảo rồi chạy:

```powershell
python -m pip install -r requirements-research.txt
$env:PYTHONPATH = 'src;.'
python -m unittest discover -s tests -v
python scripts/verify_final_evidence.py
```

Trên bash dùng `export PYTHONPATH=src:.`. Tests GPU, checkpoint hoặc dataset cần input riêng sẽ ghi skip nếu thiếu artifact.

- **Huấn luyện** — mở [hướng dẫn E0/E1/E2](docs/TRAINING.md) để chọn đúng notebook và source đã khóa.
- **Đánh giá** — [hướng dẫn tái lập](docs/evidence/final/README.md) có lệnh inference và kiểm chứng CSV/manifest. [Báo cáo](docs/evidence/final/evaluation/REPORT.md) có số mẫu đúng/sai theo nhóm và overlap.
- **Streamlit** — cài `deploy/streamlit-e2e/requirements.txt`, lấy hai artifact đúng SHA từ owner rồi chạy `python -m streamlit run deploy/streamlit-e2e/app.py --server.address 127.0.0.1 --server.port 8502`. [Cấu hình file local và Cloud](docs/DEPLOYMENT.md).

Đọc [mục lục dự án](docs/README.md) để xem hợp đồng dữ liệu, giới hạn và lịch sử phân công.
