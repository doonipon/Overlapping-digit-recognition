# Phân tách và nhận dạng chữ số chồng chéo

Đề tài môn **Nhập môn AI**. Mô hình chính dự kiến là **CapsNet 65 lớp cải biên** để nhận dạng ảnh chứa một hoặc hai chữ số viết tay.

## Phạm vi

- Đầu vào là ảnh có **một hoặc hai chữ số**; hai số có thể đứng riêng, chạm nét hoặc chồng lên nhau. Ảnh có từ ba số trở lên nằm ngoài phạm vi.
- Đầu ra là danh sách **một hoặc hai nhãn**. `[3]` khác `[3,3]`; `[3,8]` và `[8,3]` là cùng đáp án. Không yêu cầu xuất ảnh tách riêng.
- Mô hình chưa được thiết kế để tự phát hiện hoặc từ chối ảnh ngoài phạm vi.
- Dùng MNIST để tạo ảnh tổng hợp và thu thập ảnh thực tế; đánh giá riêng từng nguồn và nhóm số lượng chữ số.
- Thời gian triển khai dự kiến: **4 tuần**. MNIST là nguồn chính dự kiến; đầu vào 36×36 chỉ khóa sau pilot dữ liệu và benchmark Colab ngày 1–3.

## Tài liệu

Web demo local P06-C: [hướng dẫn chạy Gradio](docs/WEB_DEMO.md).
Bản đầu dùng **MOCK được đánh dấu rõ**, chưa tích hợp inference/checkpoint thật.

Vào [mục lục tài liệu](docs/README.md), sau đó đọc [kế hoạch và phân công hiện hành](docs/PLAN.md), [kiến trúc](docs/ARCHITECTURE.md), [dữ liệu](docs/DATA.md) và [đánh giá](docs/EVALUATION.md).

Các kết quả [khảo sát dữ liệu](docs/research/DATA_SURVEY.md) và [khảo sát hướng giải](docs/research/SOLUTION_SURVEY.md) được giữ để tra cứu. [Phân công ban đầu](docs/archive/INITIAL_TASKS.md) và [câu hỏi nghiên cứu ban đầu](docs/archive/INITIAL_RESEARCH.md) là tài liệu lưu trữ, không phải kế hoạch hiện hành.

## Cấu trúc tài liệu

```text
docs/
├── README.md
├── PLAN.md
├── ARCHITECTURE.md
├── DATA.md
├── EVALUATION.md
├── research/
│   ├── DATA_SURVEY.md
│   └── SOLUTION_SURVEY.md
└── archive/
    ├── INITIAL_TASKS.md
    └── INITIAL_RESEARCH.md
```

## Chạy unit tests

Từ thư mục gốc repository, dùng môi trường Python đã cài các phụ thuộc. Với PowerShell và `.venv` hiện có:

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Đặt `PYTHONPATH=src` để Python tìm được package `overlap_digits`. Chỉ chạy tests Margin Loss/config bằng cách thêm `-p test_losses.py` vào lệnh trên.

## Trạng thái repo

Repo hiện có tài liệu, module mapping nhãn `src/overlap_digits/labels.py` và kiểm tra nhỏ, `.gitignore` cùng `data/raw/`, `data/processed/` với `.gitkeep`. Chưa có mã mô hình, checkpoint hoặc kết quả huấn luyện. Cấu trúc code dự kiến nằm trong [ARCHITECTURE.md](docs/ARCHITECTURE.md); dữ liệu và checkpoint sẽ lưu ngoài Git.
