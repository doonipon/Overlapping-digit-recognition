# Phân tách và nhận dạng chữ số chồng chéo

Đề tài môn **Nhập môn AI**: tìm hiểu cách nhận dạng hai chữ số viết tay chồng chéo trong ảnh.

## Phạm vi đã chốt

- Mỗi ảnh cần nhận dạng **hai chữ số**; đầu ra chỉ cần **hai nhãn**, chưa yêu cầu tạo hai ảnh chữ số tách riêng.
- Cho phép hai chữ số có cùng giá trị, ví dụ `(3,3)`.
- Không xét thứ tự: `(3,8)` và `(8,3)` là cùng một đáp án.
- Nhóm dùng ảnh ghép từ chữ số viết tay và ảnh chữ số chồng chéo ngoài thực tế. Kết quả trên hai nguồn ảnh cần được đánh giá riêng.
- Thời gian dự kiến để thực hiện là khoảng **6 tuần**.

Các ví dụ cụ thể và giới hạn trường hợp xử lý đang được bổ sung tại [Issue #1](https://github.com/doonipon/Overlapping-digit-recognition/issues/1).

## Mục tiêu

- Khảo sát dữ liệu và các cách nhận dạng chữ số chồng chéo.
- Xây dựng cách làm đầu tiên và đánh giá độ chính xác của **cả cặp nhãn**, không xét thứ tự.
- Phân tích trường hợp nhận dạng sai trên ảnh ghép và ảnh ngoài thực tế.

## Cấu trúc repo

```text
data/
├── raw/                # Dữ liệu gốc trên máy từng thành viên
└── processed/          # Dữ liệu đã xử lý trên máy từng thành viên
docs/
├── RESEARCH.md         # Nội dung cần tìm hiểu
├── TASKS.md            # Phân công ban đầu
├── DATA_SURVEY.md      # Khảo sát dữ liệu
└── SOLUTION_SURVEY.md  # Khảo sát hướng giải
README.md
.gitignore
```

Dữ liệu ảnh trong `data/raw/` và `data/processed/` không được commit vào repo; mỗi thành viên tải dữ liệu theo hướng dẫn trong tài liệu khảo sát.

## Tài liệu nhóm

- [Nội dung cần tìm hiểu](docs/RESEARCH.md)
- [Phân công ban đầu](docs/TASKS.md)
- [Khảo sát dữ liệu](docs/DATA_SURVEY.md)
- [Khảo sát hướng giải](docs/SOLUTION_SURVEY.md)
