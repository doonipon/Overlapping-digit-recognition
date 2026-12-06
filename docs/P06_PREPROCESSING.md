# P06-A — Thu thập và tiền xử lý ảnh thật

P06-A chuẩn bị ảnh viết tay cho tensor CapsNet và kiểm tra nguồn, nhãn, split. P06-B phụ trách nạp checkpoint và inference. P06-C phụ trách Gradio. Dữ liệu, ảnh minh họa, config được khóa và evidence nằm ngoài Git. Dữ liệu kiểm thử tự tạo phải ghi rõ **MOCK**.

## Bộ dữ liệu chính thức real-v2

Real-v2 gồm 150 ảnh chữ số tự vẽ bằng Paint. QA và PH dùng cho real-dev
(`val`, 100 ảnh), TH dùng để đánh giá cuối (`test`, 50 ảnh). QA giữ
sample ID nhưng thay 50 ảnh chụp giấy bằng ảnh Paint. PH và TH giữ ảnh
từ real-v1. Tra cứu ảnh theo phiên bản dữ liệu, ID nguồn và hash ảnh.
Các artifact real-v1 được lưu để truy xuất lịch sử.

Cấu hình đã khóa của real-v2 là `global` với canvas 36, vùng nội dung
28, ngưỡng lấy hộp bao 0.08, `invert="auto"` và sàn nhiễu 0.025.
Thuật toán đổi polarity, trừ trung vị nền tại viền và chuẩn hóa tương
phản trước khi crop, resize giữ tỷ lệ và padding. Để tái lập, dùng
`PYTHONPATH=src`, Manifest dev đã pin, báo cáo split và JSON các ứng
viên của lượt compare. Chỉ dùng real-dev để chọn cấu hình. Dùng nguyên
JSON đã khóa từ bàn giao cho mọi lần đánh giá real-v2.

P05-B đánh giá bằng Manifest test cuối cùng, giữ lỗi xử lý trong mẫu số.
P06-B nạp JSON vào `PreprocessingConfig`, gọi `preprocess_image` và tạo
batch `[N,1,36,36]` float32 trong [0,1], nền đen, nét sáng. Đối chiếu
checkpoint, kiến trúc và mapping 65 lớp ở bước tích hợp P06-B. Bộ test
chỉ có một người viết và chỉ có ảnh Paint. Một số ảnh PH trong dev còn
viền mờ. Fixture MOCK dùng cho regression và không thuộc dữ liệu thật.

Các mô tả real-v1 và scan-style bên dưới ghi lại quá trình thử nghiệm.
Các chế độ này vẫn có thể được chọn bằng config riêng.

## 1. Thu thập và kiểm tra nhãn

Theo [DATA.md](DATA.md), mục tiêu là 120–180 ảnh, mỗi người 40–60 ảnh. Phương án 150 ảnh, mỗi người 50 ảnh, chia tương đối đều giữa `single`, `double_diff`, `double_same`, đã được nhóm xác nhận. Tập ảnh không cần đủ 65 lớp. Với ảnh đôi, ghi độ khó thủ công `none`, `low`, `medium`, `high` nếu hai người đồng thuận. Giữ biến này trong metadata thu thập. Các trường overlap đo từ mask trong Manifest real luôn là null.

1. Cả ba thành viên dùng mã người viết ổn định, ví dụ `writer-a`, `writer-b`, `writer-c`. Dùng cùng mã qua các phiên của cùng người. Chốt với nhóm trưởng trước khi thu ảnh tự viết bằng Paint hoặc trên giấy rồi chụp. Lưu file gốc ở một thư mục dữ liệu riêng. Không dùng font chữ, MNIST hoặc ảnh sinh tự động cho tập thật.
2. Mỗi ảnh được đặt một mã trung tính, ví dụ `sample-001` và `images/sample-001.png`. Đừng đưa nhãn vào mã, thư mục hoặc tên file dùng cho inference. Mã ảnh gốc `source_id` giữ nguyên cho mọi crop/biến thể, cùng nhóm người viết. Đặt `variant=yes` cho biến thể và để trống cho bản gốc. Mỗi nguồn đang dùng cần đúng một bản gốc.
3. Người cung cấp điền nhãn dự kiến và để `pending`. Một người khác xem ảnh gốc và đối chiếu nhãn. Chỉ sau khi xác nhận, điền mã người kiểm tra và chuyển sang `verified`. Khi không thống nhất, giữ `pending` hoặc ghi `excluded` kèm lý do. Giữ nguyên ảnh gốc. Không loại theo dự đoán.
4. Nhóm trưởng chỉ định cả nhóm người viết vào `val` hoặc `test` bằng JSON. Cùng người viết qua nhiều phiên vẫn thuộc một tập. Ví dụ cấu trúc `{"<mã-nhóm>": "val", "<mã-nhóm-khác>": "test"}`. Dataset `real-v1` dùng `qa → val` (50 real-dev) và `ph/th → test` (100 real-test) theo xác nhận của nhóm.

### Cột CSV

| Cột | Giá trị |
|---|---|
| `sample_id`, `image_path` | Mã duy nhất. Đường dẫn tương đối POSIX trong data root, tên file không có phần mở rộng khớp mã mẫu. |
| `source_id`, `source_group`, `variant` | ID ảnh gốc, mã người viết, trống cho bản gốc hoặc `yes` cho biến thể. Mã bắt đầu bằng chữ thường, có thể chứa số, dấu gạch ngang và gạch dưới. |
| `method`, `session` | `paint` hoặc `paper_photo`, mã phiên tùy chọn. |
| `labels`, `difficulty` | Một hoặc hai chữ số cách nhau bằng dấu cách, ví dụ `8 3`, `3 3`. Độ khó thủ công chỉ cho ảnh đôi. |
| `reviewer`, `label_status`, `exclusion_reason` | Mã người kiểm tra khác người viết. `pending`, `verified` hoặc `excluded`. Lý do bắt buộc cho `excluded`. |

## 2. Chạy kiểm tra và tạo Manifest

Từ gốc checkout P06-A chứa code này, dùng Python có NumPy, Pillow và PyTorch. Với PowerShell đặt `$env:PYTHONPATH = 'src'`. Với Colab xem hướng dẫn lấy đúng source trong [notebook](../notebooks/demo_preprocessing.ipynb), rồi đặt `PYTHONPATH` trỏ tới `src` của checkout đó. CLI chỉ xử lý dữ liệu ở đường dẫn được chỉ định, ví dụ sibling `../real-data` đã tồn tại.

```powershell
$env:PYTHONPATH = 'src'
python -B -m overlap_digits.real_data template ../real-data/collection.csv
# Sau khi người thu thập điền CSV và cung cấp ảnh
python -B -m overlap_digits.real_data check ../real-data ../real-data/collection.csv ../real-data/check.json
# Sau khi có allocation.json và baseline.json trong thư mục dữ liệu
python -B -m overlap_digits.real_data prepare ../real-data ../real-data/collection.csv ../real-data/planning-report.json --allocation ../real-data/allocation.json --config baseline.json --version real-planning-v1 --prefix planning
```

Tạo bản baseline trong `baseline.json` với nội dung `{"canvas_size":36,"content_size":28,"foreground_threshold":0.08,"invert":"auto"}`. Tên output phải mới. Trong cùng data root, lần prepare hợp lệ đầu tiên tạo khóa `.p06-split-<version>.json`. Giữ file này cùng evidence. Cùng version có thể xuất lại với báo cáo và tiền tố mới nếu allocation, metadata, ảnh, config chuẩn bị và Manifest vẫn khớp khóa. Các thay đổi cần một version mới được duyệt và phải giữ lại lịch sử mẫu đã dùng cho dev. CLI trả mã khác 0 khi kiểm tra thất bại. Với fixture dùng `--mock` và version bắt đầu bằng `MOCK-`.

`check` kiểm tra ID, ảnh đọc được, đường dẫn nằm trong thư mục dữ liệu, trùng hash, nguồn và trạng thái kiểm tra chéo. Ảnh excluded giữ trạng thái và lý do trong báo cáo, không bắt buộc đọc được ảnh nguồn. Ảnh pending còn trong đợt thu thập, chỉ verified mới được xuất. Sửa các lỗi báo về trước khi tiếp tục. Thuật toán đối chiếu SHA-256 phát hiện file trùng byte, còn biến thể của cùng nguồn cần khai cùng `source_id`. Nếu chưa biết người viết, xác minh nguồn trước khi lập split.

`prepare` tạo `planning-val.jsonl` (real-dev) và `planning-test.jsonl` (real-test) ngay tại data root để đường dẫn tương đối khớp Manifest v1. Cả hai đều dùng mapping 65 lớp hiện hành và giữ chữ số lặp. Báo cáo chứa lượng mẫu theo nhóm, trạng thái nhãn, hash ảnh/config/Manifest, và phần giao source ID, nhóm nguồn và hash. Cảnh báo mẫu ít giúp đọc hạn chế của split, không ép tỷ lệ. Dùng mã người viết, không ghi tên cá nhân.

## 3. So sánh và khóa preprocessing

Ví dụ JSON ứng viên `{"smaller":{"content_size":24},"threshold-high":{"foreground_threshold":0.15}}`. Các trường chưa khai báo dùng giá trị mặc định. Baseline luôn có trong so sánh, tất cả ứng viên dùng canvas 36. Dùng thư mục output mới ở ngoài Git và Git SHA thực tế của checkout. Khi chạy từ bản sửa local, thêm hậu tố `+worktree` và giữ patch cùng evidence.

```powershell
$source = git rev-parse HEAD
python -B -m overlap_digits.real_data compare ../real-data/planning-val.jsonl ../real-data/planning-report.json ../real-data/dev-comparison --candidates ../real-data/candidates.json --source-ref "$source+worktree"
```

Lệnh đối chiếu báo cáo và Manifest val với khóa split, kiểm tra hash ảnh và cấu hình rồi ghi `comparison.json`, JSON cho từng config, ảnh trước/sau và montage theo config. Toàn bộ ảnh dev được xử lý. Montage lấy mã mẫu tăng dần, mặc định tối đa 2 mẫu mỗi tầng nhóm nhãn và độ khó, bao gồm mẫu xử lý lỗi nếu nằm trong lượt chọn. Dùng `--limit` để mở rộng số mẫu minh họa. Kiểm tra ảnh gốc và ảnh kết quả, tỷ lệ, hướng nét, vùng crop có đủ hai chữ số, giữ mức xám và lỗi xử lý. Báo cáo có shape, dtype, min/max, finite values, determinism, nguồn code và môi trường. Ảnh trước/sau dạng preview không ghi ngược lên ảnh gốc. Chỉ chia sẻ ảnh thật đã được nhóm cho phép.

Lỗi đọc ảnh tạo một dòng lỗi cho mỗi config của ảnh đó. Lỗi preprocessing dự kiến của một config chỉ ảnh hưởng cặp ảnh/config tương ứng. Mỗi config giữ toàn bộ số mẫu dev trong mẫu số coverage, kể cả dòng lỗi.

Nhóm xem kết quả dev, ghi nhận SHA-256 của `comparison.json` đã duyệt và chọn config thủ công. Chép nguyên byte `config-<tên>.json` đã chọn vào data root dưới một tên mới. Dùng `finalize` để kiểm tra khóa, hai Manifest, hash collection, hash ảnh, provenance compare và config đã duyệt trước khi xuất Manifest cuối. Hai tập giữ nguyên mẫu, nguồn và split; Manifest cuối tham chiếu config đã chọn. Dùng tên report và prefix mới.

```powershell
python -B -m overlap_digits.real_data finalize ../real-data ../real-data/collection.csv ../real-data/planning-report.json ../real-data/dev-comparison/comparison.json ../real-data/final-report.json --comparison-sha256 <sha256-da-duyet> --config-name baseline --config-id locked-preprocessing.json --prefix final
```

Khóa áp dụng cho một dataset version trong cùng data root. Khi đổi version hoặc di chuyển dữ liệu, giữ khóa và lịch sử dev cùng evidence. Một mẫu đã dùng chọn config không trở thành test độc lập khi đổi version. Real-dev dùng để lựa chọn preprocessing. Real-test chỉ dành cho đánh giá cuối. Dataset `real-v1` đã có Manifest chuẩn bị và khóa split. Compare đủ 50 ảnh dev trên mỗi cấu hình baseline, smaller và threshold-high. Đó là lượt đối chứng trước khi thêm chế độ sửa nền P06-BG-01. Config và Manifest cuối chờ xác nhận của nhóm. Evidence nằm ngoài Git.

### P06-BG-01 và lựa chọn thuật toán loại nền

Legacy đổi polarity theo trung vị viền, dùng ngưỡng trên ảnh đã đảo để lấy
hộp bao và giữ mọi mức xám bên trong. Với ảnh giấy xám, nền sau khi đảo
vẫn vượt ngưỡng và có thể chiếm gần hết hộp bao. Hai mức ngưỡng legacy 0.08
và 0.15 cho cùng preview trên 50 ảnh real-dev.

- `background_method="legacy"` là mặc định tương thích với artifact đã pin.
  JSON cũ thiếu trường này vẫn cho hành vi và byte config legacy như trước.
- `background_method="global"` trừ mức nền trung vị tại viền. Mức nền này
  ổn định cho giấy tương đối đều; bóng hoặc gradient có thể còn lại.
- `background_method="adaptive"` trừ ảnh nền ước lượng bằng phép mở hình
  thái. Trên ảnh đã đưa về nét sáng, cửa sổ min rồi max bỏ nét sáng hẹp
  trong ảnh nền ước lượng. Bán kính bằng 8% cạnh ngắn, tối thiểu một pixel,
  tính trên ảnh làm việc có cạnh dài tối đa 512 pixel.
- `background_noise_floor` mặc định 0.025 trên dải [0,1]. Hai chế độ sửa
  nền tính `contrast = max(ink - background - noise_floor, 0)`. Ảnh được
  chia cho phân vị 95 của phần dương, với mẫu số tối thiểu bằng sàn nhiễu,
  rồi chặn trong [0,1]. Thao tác giữ nhiều mức xám ở nét và bỏ dao động nhỏ
  quanh nền. `foreground_threshold` chỉ chọn pixel tham gia hộp bao sau khi
  chuẩn hóa. Hai chế độ mới ghi cả tên thuật toán và sàn nhiễu trong JSON.
- Với `invert="auto"`, các chế độ mới so sánh hai đuôi phân vị với trung
  vị viền. Nếu hai phía chưa đủ chênh lệch, dùng dấu nền theo trung vị viền.
  `always` và `never` vẫn cho phép chỉ định polarity từ nguồn ảnh đã biết.

Hộp bao lấy tất cả vùng nét đủ ngưỡng, giữ hai chữ số rời, chạm hoặc lặp.
Resize dùng một hệ số cho cả hai chiều và căn giữa bằng padding đen.
Nét rất nhạt có thể rơi dưới sàn nhiễu hoặc bị yếu đi khi giảm ảnh lớn.
Khung, nếp gấp, bóng hẹp và vùng tối cục bộ có thể còn trong hộp bao. Nét
rộng ngang cửa sổ lọc có thể bị trừ một phần cùng nền. Xem montage dev
trước khi xác nhận config.

So sánh dùng 50 ảnh `qa` của `real-v1` và khóa cũ, gồm legacy baseline,
global và adaptive. Ảnh `ph/th` được giữ cho đánh giá cuối. Regression MOCK
có mặt nạ độc lập cho nền trắng, xám, đen, gradient, bóng, nét yếu, hai nét,
nét sát mép và ảnh trong suốt. Lệnh chạy riêng finding dùng
`python -B -m unittest discover -s tests -p test_preprocessing.py -k p06_bg_01 -v`.
Config cuối và Manifest chính thức chờ người phụ trách duyệt evidence.

### Scan-style có bước xem ảnh trung gian

Chọn `background_method="scan-v1"` để bật scan. Gọi
`enhance_document_image(image, config)` để tạo mảng xám float32 H×W
trong [0,1], nền trắng, nét tối, cạnh dài tối đa 512 pixel. Bước scan
tái sử dụng ước lượng nền adaptive và sàn tương phản. Các thành phần
8-liên thông rời, dài mỏng và sát mép hoặc có hình vệt chéo ở góc được
giảm khi ảnh còn nét ở phần trong. Các nét đi từ mép vào vùng nội dung
vẫn được xét cùng nhau.

`preprocess_scanned_image(scan, config)` đảo màu một lần rồi lấy một
hộp bao, resize giữ tỷ lệ và padding đen. `preprocess_image(image, config)`
gọi cả hai bước nối tiếp với config scan-v1. Đầu vào CapsNet vẫn là
`[1,36,36]` float32 trong [0,1]. Config legacy/global/adaptive giữ nguyên
cách xử lý và serialization. Hiệu chỉnh phối cảnh chưa áp dụng. Nếp gấp,
đường viền sát nét và nét rất mờ vẫn cần kiểm tra trực quan.

## 4. Hợp đồng preprocessing và bàn giao P06-B

- `preprocess_image` nhận `str`, `Path`, PIL Image, NumPy array hoặc PyTorch Tensor dense không lượng tử hóa. Dữ liệu dạng mảng chấp nhận `H×W`, `H×W×C` hoặc `C×H×W` với C bằng 1, 3 hoặc 4. Nếu cả trục đầu và cuối đều có thể là kênh, truyền PIL hoặc ảnh xám 2D.
- Mảng số nguyên dùng dải `[0,255]` và luôn chia 255. Mảng số thực có toàn bộ pixel trong `[0,1]` dùng trực tiếp, nếu có pixel lớn hơn 1 thì cả mảng dùng dải `[0,255]`. Chấp nhận RGBA, ghép lên nền trắng. Path và PIL đọc theo EXIF rồi chuyển xám.
- Âm, vượt 255, NaN, infinity, ảnh rỗng/trơn, không tìm thấy nét, shape sai hoặc nhập nhằng gây `ValueError`. Kiểu không hỗ trợ gây `TypeError`. File thiếu gây `FileNotFoundError`, ảnh lỗi có thể gây lỗi đọc từ Pillow.
- Mặc định legacy dùng trung vị viền để xác định polarity. Mọi chế độ lấy một hộp bao toàn bộ nét, resize giữ tỷ lệ trong vùng 28×28 và căn giữa lên nền đen. Config định rõ các chế độ sửa nền trước crop. Các mức xám được giữ trong giới hạn lượng tử 8 bit của bước resize. Cùng ảnh và config cho kết quả deterministic trong cùng môi trường.
- Nền không đều, khung, bóng, nét sát mép hoặc tương phản thấp có thể làm chọn polarity hoặc crop chưa tốt. Xem trên real-dev để xác định giới hạn. Module chỉ dành cho ảnh một hoặc hai chữ số và không tự xác định số chữ số.

```python
import json
from pathlib import Path
from overlap_digits.preprocessing import PreprocessingConfig, preprocess_image

config = PreprocessingConfig(**json.loads(Path("locked-preprocessing.json").read_text(encoding="utf-8")))
image_tensor = preprocess_image(image_path, config)  # [1,36,36], float32 hữu hạn trong [0,1]
batch = image_tensor.unsqueeze(0)  # [1,1,36,36]; dùng torch.stack cho nhiều ảnh.
```

P04 ghi preprocessing `{"version":"p04-png-v1","scale":"uint8/255"}` cho ảnh PNG synthetic đã được generator tạo đúng canvas. Giữ metadata đó và validation checkpoint. P06-A xử lý ảnh thật mới với polarity, crop, resize và padding. Đề xuất P06-B đọc config real riêng và lưu hash của config trong provenance inference bên cạnh ID checkpoint. Nhóm trưởng cần chốt trường metadata inference và phiên bản config; không ghi đè metadata P04. Chỉ truyền ảnh và config cho preprocessing, không truyền nhãn, nhóm nhãn hoặc độ khó làm đầu vào mô hình.

## 5. Kiểm thử và nghiệm thu dữ liệu thật

```powershell
$env:PYTHONPATH = 'src'
python -B -m unittest discover -s tests -p 'test_preprocessing.py' -v
python -B -m unittest discover -s tests -p 'test_real_data.py' -v
python -B -m unittest discover -s tests -v
python -m pip check
git diff --check
```

Notebook dùng lại module, hỗ trợ ảnh minh họa MOCK, thư mục trên local/Drive, upload Colab hay so sánh một manifest dev. Dùng đúng checkout P06-A chứa patch khi notebook và CLI chưa có trong nhánh remote. Dọn cell outputs trước khi chia sẻ notebook. Nghiệm thu cần cả ba thành viên đóng góp ảnh, kiểm tra chéo nhãn, chốt allocation, tạo Manifest chính thức, xác minh leakage thực, so sánh trên real-dev, chốt config, khóa dữ liệu/evidence và review độc lập PR #28.

### Khóa finalize và đăng ký artifact lịch sử

Mỗi dataset version trong một data root chuẩn hóa có tối đa một kết quả chính thức. Khi tạo khóa split mới, `prepare` xuất thêm `.p06-ready-<version>.json` ràng buộc quyền finalize lần đầu với SHA-256 của khóa split. Chạy lại `prepare` trên khóa split lịch sử không cấp quyền này. Thay đổi config đã khóa yêu cầu dataset version mới.

`finalize` kiểm tra provenance rồi giữ chỗ bằng hard link độc quyền tại `.p06-final-<version>.json`. Khóa ở trạng thái `pending` trong khi xuất báo cáo và hai Manifest. Sau khi xuất thành công, pipeline thay file khóa bằng JSON hoàn chỉnh theo thao tác đổi tên atomic trên cùng filesystem. Cùng một root/version chỉ có một tiến trình giữ được chỗ, kể cả khi dùng tên config hoặc output khác. Khóa `finalized` lưu phiên bản định dạng, định danh config và Manifest, SHA-256 của collection, split lock, comparison, báo cáo finalize và các artifact cuối. Cơ chế này cần filesystem hỗ trợ hard link, chỉ có hiệu lực trong data root này và không có registry giữa các máy.

Nếu thấy `pending`, giữ nguyên khóa và các file đang có, dừng các tiến trình ghi và kiểm tra provenance trong khóa. Đối chiếu với collection, split lock và comparison đã pin. Nếu mọi artifact đã xuất đầy đủ, bàn giao báo cáo và hash cho người quản lý dữ liệu xác nhận và xử lý khóa dưới quyền bảo trì. Nếu thiếu artifact hoặc hash sai, lưu bằng chứng và dùng dataset version mới sau khi người quản lý xác nhận. Pipeline không tự xóa khóa hoặc ghi đè output.

Artifact lịch sử cần công bố rõ báo cáo finalize và SHA-256 đã được người phụ trách duyệt, kể cả khi báo cáo nằm ngoài data root. CLI đối chiếu collection, nguồn ảnh, split, comparison, config và hai Manifest; kiểm tra Manifest mâu thuẫn trong data root theo tên output của pipeline. Bộ artifact ngoài data root không được tự phát hiện. Một split lịch sử thiếu quyền finalize bị từ chối dù không tìm thấy báo cáo, áp dụng cả với real-v1.

```powershell
python -B -m overlap_digits.real_data adopt ../real-data ../real-data/collection.csv ../evidence/planning-report.json ../evidence/comparison.json ../evidence/final-report.json --report-sha256 <sha256-bao-cao-da-duyet>
python -B -m overlap_digits.real_data adopt ../real-data ../real-data/collection.csv ../evidence/planning-report.json ../evidence/comparison.json ../evidence/final-report.json --report-sha256 <sha256-bao-cao-da-duyet> --verify-only
```

Adoption chỉ xuất file khóa sau khi xác minh xong. Cờ `--verify-only` đối chiếu lại khóa và artifact theo chế độ chỉ đọc. Nếu adoption gián đoạn trước khi xuất khóa, chạy lại với cùng evidence. Nếu khóa đã xuất, dùng `--verify-only`.

## Preprocessing của bản phát hành

Ứng dụng E2 nạp [cấu hình global real-v2 đã khóa](../configs/locked-preprocessing-real-v2.json). Preprocessing này dùng cho ảnh Paint và ảnh tải lên. Synthetic đánh giá giữ PNG chuẩn P04 và chỉ chia 255. [Audit real-dev/test](evidence/final/provenance/data_audit.json)
