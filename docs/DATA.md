# Quy ước dữ liệu và nhãn

Nguồn chính dự kiến: MNIST. Kích thước ảnh và quy mô dữ liệu được khóa sau bước kiểm tra mẫu ảnh và benchmark Colab.

## 0. Nguồn dữ liệu

| Nguồn | Có gì | Phù hợp với project | Hạn chế/đề xuất |
| --- | --- | --- | --- |
| [MNIST qua CVDF](https://github.com/cvdfoundation/mnist) | 60.000 ảnh train, 10.000 test; chữ số đơn | Nguồn chính để tự ghép hai ảnh, lưu nhãn và ID nguồn | Không phải ảnh chồng có sẵn hoặc ảnh chụp thực tế |
| [MNIST trên Kaggle, nguồn nhóm đã khảo sát](https://www.kaggle.com/datasets/hojjatk/mnist-dataset) | Bốn tệp IDX của MNIST; [khảo sát và cách đặt tệp](research/DATA_SURVEY.md) | Cách tải thủ công đã được thành viên khảo sát | Cần xác minh điều kiện sử dụng tại trang tải; bố trí IDX trực tiếp trong `data/raw/` cần loader phù hợp |
| [MNIST qua torchvision](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html) | Loader và chức năng tải dữ liệu | Cách tải ưu tiên khi triển khai PyTorch/Colab | Cần thử tải trên môi trường thực tế; không gọi là đã tải khi mới đọc tài liệu |
| [Generator MultiMNIST của tác giả CapsNet](https://github.com/Sarasra/models/tree/master/research/capsules) | README chỉ tới input_data/mnist/mnist_shift.py để tạo ảnh | Tham khảo cách dựng dữ liệu từ nghiên cứu gốc | Bộ bài báo khác lớp; nhóm cần bổ sung cặp lặp, không dùng nguyên label top-2 |
| [EMNIST Digits của NIST](https://www.nist.gov/itl/products-and-services/emnist-dataset) | 280.000 ảnh chữ số đơn 28×28, 10 lớp cân bằng | Nguồn dự phòng nếu cần thêm nét chữ | Chưa cần tăng phạm vi trong 4 tuần; không tự coi độc lập với MNIST vì cùng họ nguồn NIST |
| [MultiDigitMNIST](https://github.com/shaohua0116/MultiDigitMNIST) | Bộ nhiều số và generator | Chỉ tham khảo | Đã đọc generator: đặt số vào vùng ngang riêng; ghép nguồn MNIST train/test rồi chia theo lớp chuỗi. Không dùng nguyên trạng cho ảnh chồng và bài toán chia theo nguồn của nhóm |

Nguồn MNIST gốc được CVDF dẫn tại [trang LeCun](http://yann.lecun.com/exdb/mnist/). CVDF nêu được tác giả cho phép lưu bản sao. Không tự suy ra mọi dữ liệu là MIT/CC0 từ license của mã tải; ghi nguồn, citation và điều kiện sử dụng tại nguồn, giữ dữ liệu ngoài Git.

Mã nguồn torchvision hiện khai báo mirror OSSCI và LeCun, cùng checksum bốn tệp IDX. Xem [mã loader chính thức](https://docs.pytorch.org/vision/stable/_modules/torchvision/datasets/mnist.html). Tải bằng `torchvision.datasets.MNIST(..., download=True)`. Với root `data/raw`, loader lưu dưới `data/raw/MNIST/raw/`; nếu dùng bốn IDX trực tiếp ở `data/raw/`, cần loader tương ứng hoặc chuyển về cấu trúc của torchvision.

**Nguồn đề xuất:** MNIST chuẩn để tạo ảnh một chữ số và ảnh hai chữ số (cặp giống hoặc khác nhãn). Ảnh thực tế gồm cả ảnh đơn và đôi do nhóm thu thập để đánh giá riêng.

**Trước khi khóa đầu vào (ngày 1–3):**

1. Tải thử MNIST trên Colab, kiểm tra số ảnh/nhãn/checksum và xem montage ảnh gốc.
2. Tạo pilot phủ 65 lớp (10 đơn, 55 đôi). Nếu xem hai mẫu mỗi lớp, cần ít nhất 130 ảnh; ghi ảnh khó đọc và mức chồng cho mẫu đôi. Đây là số ảnh cần kiểm tra, chưa phải quy mô huấn luyện.
3. Thử canvas 36×36 như thiết lập bài báo. Chỉ đổi kích thước khi mẫu ảnh hoặc tài nguyên cho thấy cần; khi đổi phải cập nhật offsets, tensor shapes, bộ nhớ và preprocessing cùng lúc.
4. Đo RAM/VRAM, thời gian batch và một epoch nhỏ; cả ba cùng review rồi mới khóa kích thước đầu vào và quy mô dữ liệu v1. Không chọn bằng test cuối.
5. Xem ảnh đơn và đôi vẽ/chụp thật ở độ phân giải gốc để kiểm tra preprocessing có giữ được toàn bộ chữ số. Dữ liệu gốc giữ nguyên; resize/pad chỉ là bước vào mô hình.

## 1. Nhãn và tập chia

- `labels` là danh sách dài 1 hoặc 2 gồm số 0–9. Với hai nhãn, sắp tăng dần và giữ số lặp. `digit_count = len(labels)`. Có 65 `class_id`: 0–9 cho `[0]`–`[9]`, 10–64 cho các cặp `(0,0),(0,1),...,(9,9)` theo thứ tự từ điển.
- MNIST train gốc: chia 54.000 train / 6.000 validation bằng seed cố định và phân tầng theo chữ số. MNIST test gốc: 10.000 ảnh chỉ dùng test.
- Chia ảnh gốc trước khi tạo bất kỳ mẫu đơn/đôi nào. ID gồm tên bộ chia gốc và chỉ số ảnh, không chỉ số đơn thuần.
- Mẫu đơn dùng một `source_id`; mẫu đôi dùng hai `source_id` khác nhau kể cả khi cùng nhãn. Không ghép một ảnh với chính nó để giả làm hai chữ số.
- Chia ảnh nguồn trước khi tạo cả mẫu đơn và đôi. Assert giao `source_id` giữa train/val/test bằng rỗng; cùng ảnh nguồn không được xuất hiện ở hai split dù vai trò là mẫu đơn hay thành phần mẫu đôi. Biến thể từ cùng ảnh nguồn luôn ở cùng split.

## 2. Sinh ảnh tổng hợp

Cấu hình pilot: ảnh xám nền đen, nét sáng, canvas 36×36, giá trị [0,1]. Mẫu đơn đặt một ảnh MNIST 28×28; mẫu đôi đặt hai ảnh MNIST 28×28. Mỗi ảnh nguồn ở cả hai loại lấy offset nguyên 0..8 theo mỗi trục, tương đương dịch tối đa 4 pixel quanh vị trí giữa. Dùng cùng phân bố offset, quy tắc đặt ảnh, nền, chuẩn hóa và tiền xử lý; không tạo dấu hiệu số lượng giả do vị trí hoặc padding khác nhau. Chỉ khóa canvas và offset sau khi xem ảnh, chạy benchmark Colab ngày 1–3; nếu đổi canvas phải cập nhật generator, preprocessing và shape mô hình cùng lúc. Mẫu đôi ban đầu dùng `clip(s1+s2,0,1)`; phép max hoặc trộn khác là thí nghiệm sau. Không xoay/đổi tỉ lệ trong bản đầu; thêm biến đổi có kiểm soát sau khi bản gốc chạy.

Quy mô smoke test, train/validation/test và tỷ lệ của ba nhóm (một số, hai số khác nhau, hai số giống nhau) được chốt sau pilot và benchmark, dựa trên thời gian chạy, độ phủ lớp và khả năng thu thập ảnh thật. Ghi cả số lượng lẫn tỷ lệ từng nhóm cho train, validation và test; giữ validation/test cố định sau khi khóa. Ghi số mẫu từng lớp và từng nhóm. Cân bằng 65 lớp là một chiến lược thử nghiệm, không đại diện tần suất ngoài thực tế; ghi rõ chiến lược lấy mẫu và báo cáo phân bố. Nếu tái lấy mẫu động khi train, lưu seed theo epoch và quy tắc sinh; validation/test phải cố định. Tránh sinh trùng chính xác một cấu hình ảnh trong cùng manifest nếu có thể; ghi số ảnh nguồn được tái dùng.

## 3. Định nghĩa mức chồng

Chỉ với mẫu đôi, từ hai ảnh nguồn đã đặt vào canvas, tạo mask nét bằng ngưỡng `pixel > 0.1`. Mẫu đơn có `overlap_ratio` và `overlap_bin` là null/không áp dụng; không xếp vào nhóm đôi `r=0`. Định nghĩa:

`overlap_ratio = |mask1 giao mask2| / min(|mask1|, |mask2|)`.

Mẫu có mask rỗng là lỗi dữ liệu. Các nhóm khởi đầu: không giao `r=0`; ít `0<r<=0.15`; vừa `0.15<r<=0.35`; nhiều `r>0.35`. Đây là quy tắc của nhóm, KHÔNG phải “80% overlap” của bounding box trong bài báo. Không so trực tiếp hai con số này.

Trước khi khóa dữ liệu, cả nhóm cần chốt ảnh nào thuộc phạm vi: nét đè lên nhau, chỉ chạm nét, hoặc chỉ đứng sát nhau. Ghi quy tắc nhận/loại và ví dụ trong phiên bản dữ liệu; không suy ra ảnh `r=0` tự động là ảnh ngoài phạm vi. Với ảnh thật, hai người kiểm tra nhãn và trường hợp khó đọc trước khi chia real-dev/real-test.

Chạy pilot để kiểm tra mỗi nhóm có đủ mẫu; nếu điều chỉnh ngưỡng, chốt bằng train/val trước khi khóa test. Không xóa ảnh test vì mô hình dự đoán sai. Báo cáo số mẫu từng nhóm; nhóm quá ít mẫu được ghi hạn chế. Kiểm tra thủ công ảnh trước khi khóa dữ liệu; lưu lý do loại ảnh không thể đọc, không dùng dự đoán mô hình để quyết định loại.

## 4. Manifest tối thiểu

| Trường | Ý nghĩa |
| --- | --- |
| `schema_version`, `dataset_version` | Phiên bản định dạng và bộ dữ liệu |
| `sample_id`, `split`, `domain` | ID duy nhất; train/val/test; synthetic/real |
| `labels`, `class_id`, `digit_count` | Danh sách 1/2 nhãn, ID 0–64 và số lượng chữ số |
| `source_ids`, `source_group` | Synthetic: đúng 1 ID ảnh MNIST cho mẫu đơn, đúng 2 ID khác nhau cho mẫu đôi; real: ID ảnh gốc và nhóm người viết/phiên/nguồn |
| `seed`, `offsets`, `blend_mode` | Offset có 1 hoặc 2 vị trí theo số ảnh nguồn synthetic; `blend_mode=null` cho mẫu đơn, giá trị đã khai báo cho mẫu đôi |
| `overlap_ratio`, `overlap_bin` | Chỉ tính cho mẫu đôi synthetic khi biết hai mask; mẫu đơn và real không có mask để `null`, không dùng `0` giả |
| `image_path` | Đường dẫn tương đối hoặc khóa tái tạo |
| `label_status`, `exclusion_reason` | Trạng thái kiểm tra nhãn; lý do loại nếu có |

Manifest JSONL và config sinh dữ liệu phải đủ tạo lại ảnh synthetic. Ràng buộc kiểm tra: `digit_count=len(labels)`, `class_id` khớp danh sách nhãn, `source_ids` có 1/2 phần tử cho synthetic đơn/đôi, `offsets` có cùng số vị trí; các trường không áp dụng dùng `null`. Với real, `source_ids` chứa ID ảnh gốc (một ảnh dù có hai chữ số); `source_group` ghi người vẽ/phiên/nguồn để chia tập. Lưu chính sách dùng ảnh và lịch sử xử lý; không đưa thông tin cá nhân không cần thiết lên repo. Dùng `domain=real` và `split=val` cho real-dev, `split=test` cho real-test; không trộn real-dev vào synthetic validation khi chọn checkpoint mô hình chính.

## 5. Ảnh thực tế

Mục tiêu thu thập ban đầu 120–180 ảnh đọc được, gồm ảnh một số, hai số khác nhau và hai số giống nhau với nhiều mức khó; đây là mục tiêu khả thi cần kiểm tra, không phải mẫu đại diện dân số hay đủ phủ 65 lớp. Mỗi thành viên góp 40–60 ảnh và một người khác kiểm tra nhãn. Không cố đủ mọi ô lớp × độ khó với tập nhỏ.

Chia theo người vẽ/phiên/ảnh nguồn thành real-dev và real-test, ưu tiên không chung người vẽ nếu đủ nguồn. Ghi rõ nếu chỉ có vài người viết và chưa đánh giá được khả năng tổng quát sang người mới. Dùng real-dev để chọn riêng tiền xử lý ảnh thật; khóa real-test trước khi xem kết quả. Không dùng real-test để chọn kích thước, tỷ lệ lấy mẫu, checkpoint hay ngưỡng xử lý. Bản chính huấn luyện trên synthetic; nếu fine-tune real phải tách train/val/test theo nhóm và báo cáo như thí nghiệm mới.

Tiền xử lý real: xác định polarity, chuyển xám, lấy vùng chứa toàn bộ một hoặc hai chữ số, giữ tỉ lệ và pad về kích thước đầu vào đã khóa sau pilot (36×36 là ứng viên). Không crop riêng từng chữ số bằng nhãn thật. Khóa quy tắc trên real-dev và áp dụng chung. Không có mask nguồn thật thì không gán overlap_ratio pixel giả; có thể gắn nhóm khó thủ công với tiêu chí và hai người đồng thuận, trình bày riêng với nhóm synthetic.

## 6. Kiểm tra bắt buộc

- 65 lớp ánh xạ hai chiều đúng; `[3]` khác `[3,3]`; `[8,3]` chuẩn hóa thành `[3,8]`; `digit_count` khớp độ dài `labels`.
- Không trùng source/group qua split; manifest không trùng sample_id; ảnh và nhãn khớp.
- Shape theo kích thước đầu vào đã khóa sau pilot (ứng viên 1×36×36), hữu hạn, đúng dải giá trị; cùng config/seed cho ảnh giống nhau.
- Xem montage mẫu đơn, cặp lặp, cặp khác nhau và từng mức chồng của mẫu đôi trước khi khóa test.
- Lưu báo cáo đếm 65 lớp, ba nhóm số lượng/kiểu cặp, nguồn, mức chồng của mẫu đôi và hash manifest. Không commit toàn bộ dữ liệu hoặc checkpoint.
