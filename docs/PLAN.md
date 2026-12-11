# Phân công phối hợp trong 4 tuần

Thời lượng: 4 tuần. Dùng Google Colab để huấn luyện và Google Drive để lưu checkpoint, cấu hình và kết quả.

Thứ tự phụ thuộc: chốt hợp đồng dữ liệu/checkpoint/dự đoán → mẫu nhỏ và metric tính tay → forward/loss → train/resume → đánh giá/demo → báo cáo. Metric và khung demo có thể dùng dữ liệu giả theo giao diện đã thống nhất từ tuần 1. Hoãn ICA/PCA, CNN, Max-Min. MNIST là nguồn đề xuất; kích thước đầu vào phải qua pilot ngày 1–3.

## 1. Nguyên tắc cân bằng

Mỗi gói có một người chịu trách nhiệm cuối, một người cùng viết/chạy và một người kiểm tra độc lập. Owner điều phối và sửa lỗi phần mình, không có nghĩa làm một mình. Mỗi người phải viết code ở cả phần dữ liệu, mô hình hoặc huấn luyện, và phần đầu ra/đánh giá. Review chỉ được tính khi có kết quả kiểm tra, không chỉ đọc PR rồi đồng ý.

Rà khối lượng sau tuần 1; điều chỉnh gói việc nếu thời gian thực tế giữa các thành viên lệch quá khoảng 20%.

## 2. Chia theo gói công việc

| ID | Gói việc | Chịu trách nhiệm | Cùng thực hiện | Kiểm tra độc lập | Giờ chủ động dự kiến của cả gói |
| --- | --- | --- | --- | --- | --- |
| P01 | Khảo sát nguồn, pilot ảnh đơn/đôi và chốt hợp đồng dữ liệu | QuynhAnh17122006 | doonipon | TahoPhuong | 8–10 |
| P02 | Generator/manifest đơn/đôi; nhãn và kiểm tra chia tập | QuynhAnh17122006 làm generator; TahoPhuong làm labels/split checks | Hai người ghép PR chung giao diện | doonipon | 14–18 |
| P03 | CapsNet 65 lớp: Conv/PrimaryCaps và routing | doonipon làm routing, giao diện toàn mô hình; TahoPhuong làm Conv/PrimaryCaps | Hai người tích hợp forward và kiểm tra shape | QuynhAnh17122006 chạy/giải thích forward | 20–24 |
| P04 | Loss, train/val và checkpoint/resume trên Colab | QuynhAnh17122006 làm vòng train/checkpoint; doonipon làm margin loss/config | Hai người chạy pilot và debug gradient | TahoPhuong chạy lại/resume | 18–22 |
| P05 | Metric, predictions, ảnh lỗi và đánh giá cuối | TahoPhuong làm metric/report; doonipon làm kiểm tra predictions/benchmark | Hai người đối chiếu kết quả tính tay | QuynhAnh17122006 rà nhóm nguồn và test lock | 12–16 |
| P06 | Ảnh thật, preprocessing và predict/demo | TahoPhuong làm predict/demo; QuynhAnh17122006 làm preprocessing | Cùng nối checkpoint với ảnh mới | doonipon chạy từ đầu theo hướng dẫn | 14–18 |
| P06-C | Web Demo Gradio trong 3 ngày | TahoPhuong làm giao diện và tích hợp | QuynhAnh17122006 phối hợp preprocessing và kiểm tra đầu vào | doonipon review độc lập, kiểm thử end-to-end và nghiệm thu | 10–14 |
| P07 | Báo cáo, sơ đồ, tái lập và bàn giao | Cả ba, chia phần và review chéo | doonipon tích hợp bản cuối | Mỗi người kiểm phần của người khác | 15–18 |

Tổng dự kiến khoảng 111–140 giờ chủ động cả nhóm trong 4 tuần, gồm 10–14 giờ bổ sung cho P06-C, chưa tính máy chạy không cần theo dõi. Riêng P06-C dự kiến TahoPhuong 5–7 giờ, QuynhAnh17122006 2–3 giờ và doonipon 3–4 giờ. Bình quân toàn dự án khoảng 37–47 giờ/người; rà lại phân bổ thực tế khi chốt lịch P06-C. Các ước lượng P01–P07 hiện có giữ nguyên.

## 3. Các mốc tuần và đổi người chạy

| Tuần | doonipon | QuynhAnh17122006 | TahoPhuong | Mốc chung |
| --- | --- | --- | --- | --- |
| 1 | Cùng duyệt pilot đơn/đôi; chốt hợp đồng model rồi viết routing | Khảo sát/tải MNIST; generator/manifest đơn/đôi; Colab/data loader | Nhãn 65 lớp, split checks, Conv/PrimaryCaps; metric/demo khung bằng dữ liệu giả | Cả ba chốt hợp đồng, hiểu dữ liệu và giải thích được forward 65 lớp; dữ liệu nhỏ đi qua mô hình |
| 2 | Margin loss/config, debug routing cùng hai bạn | Train/val, checkpoint và resume; cùng kiểm gradient | Tích hợp PrimaryCaps, metric, predict dùng checkpoint | Có run pilot và demo dự đoán đầu tiên; Taho chạy lại train, Quỳnh Anh giải thích routing |
| 3 | Chạy một run cuối; kiểm predictions và benchmark | Chạy một run cuối; khóa dữ liệu; preprocessing ảnh thật | Chạy một run cuối nếu có tài nguyên; bảng lỗi và demo | Config chọn bằng val; test khóa; mỗi người phân tích ít nhất một nhóm lỗi |
| 4 | Viết routing/loss và tổng hợp báo cáo; chạy demo của Taho | Viết dữ liệu/train; chạy evaluate từ đầu | Viết PrimaryCaps/evaluation/demo; tái tạo dữ liệu từ hướng dẫn | Dự phòng sửa lỗi tích hợp và Colab; mỗi người chạy được cả luồng bằng hướng dẫn, thuyết trình phần ngoài sở trường |

Các run tuần 3 có cùng config và dataset hash, khác seed khi đã khóa cấu hình. Không chạy ba cấu hình tùy ý rồi chọn theo test. Nếu thiếu GPU, giảm số run và chia phiên; không coi mỗi người một GPU là tài nguyên được bảo đảm.

### P06-C — Lịch web demo Gradio trong 3 ngày

P06-C dùng lại preprocessing từ P06-A (#24), model P03 (#18),
checkpoint/config P04 (#19) và giao diện inference CPU từ P06-B (#25).
P06-A tiếp tục chịu trách nhiệm xử lý ảnh; P06-B tiếp tục chịu trách nhiệm
nạp checkpoint, inference và giải mã. P06-C gọi lại các thành phần này.

Có thể dựng giao diện bằng đầu ra giả được ghi rõ khi interface đã thống nhất.
Mốc nghiệm thu 3 ngày cần model, preprocessing, checkpoint và inference CPU
khả dụng để hoàn tất tích hợp vào ngày 2.

Lịch mục tiêu là **01–03/12/2026**, phụ thuộc tiến độ P03/P04/P06-A/P06-B.
Được phép điều chỉnh lịch nếu checkpoint hoặc inference chưa sẵn sàng.

| Ngày | Công việc | Kết quả cần có |
| --- | --- | --- |
| 1 — 01/12/2026 | TahoPhuong dựng giao diện upload, xem ảnh và kết quả; thống nhất cách gọi inference với QuynhAnh17122006 | Giao diện chạy local, hợp đồng đầu vào/đầu ra rõ ràng |
| 2 — 02/12/2026 | Tích hợp preprocessing/model/checkpoint qua P06-B; thử inference CPU | Dự đoán ảnh đơn, đôi khác nhãn và đôi cùng nhãn bằng checkpoint thật |
| 3 — 03/12/2026 | Cả nhóm kiểm thử, sửa lỗi; hoàn thiện README; doonipon chạy end-to-end và nghiệm thu | Demo tái lập được trên máy cá nhân và có evidence |

Ngày lịch cụ thể chốt theo tiến độ phụ thuộc. Nếu checkpoint chưa sẵn sàng,
ghi rõ blocker và điều chỉnh lịch nghiệm thu.

## 4. Nghiệm thu từng gói

### P01 — Nguồn và pilot, ngày 1–3

- [ ] Link nguồn/loader, định dạng, citation và vị trí lưu được ghi rõ trong DATA.md.
- [ ] MNIST tải thử thành công, xem ảnh gốc; tạo và review pilot phủ 65 lớp, ít nhất 130 ảnh nếu xem hai mẫu mỗi lớp.
- [ ] Xem ảnh thật mẫu; benchmark cấu hình 36×36 trước khi khóa input và shape.
- [ ] Chốt schema manifest (`labels`, `class_id`, `digit_count`, `source_ids`, null), cấu trúc checkpoint và prediction CSV theo [ARCHITECTURE.md](ARCHITECTURE.md) bằng review ba người trước khi viết các phần phụ thuộc; giữ phạm vi không xuất ảnh tách riêng.

Bằng chứng: montage, thống kê, benchmark Colab, config pilot và bản chốt giao diện ngắn.

### P02 — Dữ liệu và kiểm tra, smoke ngày 4–5, v1 ngày 10

- [ ] Generator seed/source_id/offsets/manifest tái tạo được cho mẫu đơn và đôi với cùng quy trình canvas/chuẩn hóa.
- [ ] Mapping 65 lớp giữ số lượng và cặp lặp; mẫu đơn một source_id, mẫu đôi hai source_id khác nhau kể cả cùng nhãn.
- [ ] Không giao source/group qua split dù nguồn dùng ở mẫu đơn hay đôi; val/test cố định; đủ sample_id và thống kê mức chồng chỉ cho mẫu đôi.
- [ ] Người review tái tạo ảnh và giải thích được cách tránh rò rỉ.

Bằng chứng: manifest mẫu đơn/đôi, thống kê split/nhóm, kết quả kiểm tra rò rỉ và ảnh tái tạo từ seed.

### P03 — Mô hình, forward ngày 7, tích hợp ngày 10

- [ ] Conv/PrimaryCaps và routing có giao diện thống nhất theo input đã khóa.
- [ ] Squash/vote/Softmax axis/reset đúng, có epsilon; shape và gradient hữu hạn.
- [ ] Output 65 capsule lớp, routing Softmax theo 65 lớp, decode đúng danh sách một/hai nhãn; giới hạn không tách ảnh được ghi rõ.
- [ ] Quỳnh Anh chạy forward bằng dữ liệu của mình và giải thích ý nghĩa tensor ở từng bước.

Bằng chứng: log shape từ đầu vào đến 65 capsule, kiểm tra coupling/gradient hữu hạn và ví dụ giải mã.

### P04 — Huấn luyện, pilot ngày 14

- [ ] Margin loss và train/val hoạt động, kiểm tra học tập nhỏ.
- [ ] Best checkpoint theo validation all-label accuracy; last lưu optimizer/epoch/config/seed/commit/hash.
- [ ] Thử ngắt/resume; ghi RAM và thời gian; notebook gọi module.
- [ ] TahoPhuong chạy lại train/resume bằng hướng dẫn; cả ba đọc được learning curves.

Bằng chứng: config, log học tập nhỏ, checkpoint best/last và lần resume được ghi lại.

### P05 — Đánh giá, bản nhỏ ngày 6, cuối ngày 21

- [ ] Metric khớp ví dụ `[3]`, `[3,3]`, `[3,8]`, đổi thứ tự và dự đoán sai số lượng; có all-label và digit-count accuracy.
- [ ] Predictions đủ mọi mẫu; bảng synthetic/real tách một số, hai số khác nhau và hai số giống nhau, ghi N từng nhóm.
- [ ] Ảnh lỗi có nhãn đúng/dự đoán và quy tắc chọn, không bỏ lỗi bất lợi.
- [ ] Mỗi người phân tích một nhóm lỗi và đề xuất nguyên nhân có bằng chứng, không tối ưu theo test.

Bằng chứng: ví dụ metric tính tay, prediction CSV đủ mẫu, bảng N/accuracy theo nhóm và ảnh lỗi có quy tắc chọn.

### P06 — Demo, khung tuần 1, tích hợp tuần 2, hoàn thiện ngày 21

- [ ] Thu thập ảnh thật một/hai số do cả ba góp; nhãn kiểm tra chéo và dev/test theo nhóm nguồn.
- [ ] Preprocessing chọn bằng real-dev, predict dùng đúng config/checkpoint cho cả ảnh đơn và đôi.
- [ ] Notebook hoặc CLI nhận ảnh mới trả danh sách một/hai nhãn; CPU inference thử được.
- [ ] doonipon chạy từ hướng dẫn, không sửa code của tác giả để chạy; giới hạn ảnh từ ba số trở lên hiển thị rõ, không tuyên bố tự từ chối.

Bằng chứng: ảnh đơn/đôi có nguồn và nhãn kiểm tra chéo, config preprocessing, lần chạy demo trên CPU.

### P06-C — Web Demo Gradio, 3 ngày

- [ ] Giao diện Gradio cho phép upload ảnh và hiển thị ảnh đầu vào cùng kết quả dự đoán.
- [ ] Dùng lại preprocessing, CapsNet, checkpoint/config và inference CPU của dự án.
- [ ] Kết quả là danh sách một hoặc hai nhãn, không xét thứ tự và giữ chữ số lặp.
- [ ] Kiểm thử ảnh đơn, đôi khác nhãn và đôi cùng nhãn bằng checkpoint thật.
- [ ] Ảnh thiếu/hỏng/không đọc được và checkpoint thiếu/không tương thích có thông báo rõ ràng; không hiển thị kết quả cũ như dự đoán mới khi lỗi.
- [ ] Giao diện ghi rõ phạm vi một hoặc hai chữ số. Ảnh từ ba chữ số trở lên nằm ngoài phạm vi; không tuyên bố mô hình tự phát hiện và từ chối.
- [ ] README hướng dẫn cài dependency, đặt checkpoint/config và chạy demo trên máy cá nhân.
- [ ] doonipon chạy lại end-to-end từ README trên CPU mà không sửa code của tác giả.

Phạm vi P06-C là web demo local bằng Gradio. Không triển khai đăng nhập,
database, API server riêng, frontend React hoặc yêu cầu cloud deployment.
P06-C không thay đổi tiêu chí ML, metric hoặc quy tắc chọn checkpoint.

Bằng chứng: lệnh và môi trường chạy, phiên bản code/checkpoint/config,
ảnh chụp giao diện, kết quả ba nhóm ảnh và các trường hợp lỗi.

### P07 — Bàn giao, ngày 22–28

- [ ] Mỗi người viết phần mình và review phần người khác; không dồn báo cáo cho một người.
- [ ] README tái tạo dữ liệu, train/resume, evaluate, predict; checkpoint ngoài Git truy cập được.
- [ ] Bàn giao README chạy Gradio local, dependency, cách lấy checkpoint/config và các giới hạn đã biết.
- [ ] Lưu evidence nghiệm thu P06-C và hướng dẫn tái chạy demo trên CPU.
- [ ] Cả ba chạy toàn luồng nhỏ và dự đoán bằng checkpoint cuối; không bắt buộc train lại toàn bộ ba lần.
- [ ] Mỗi người giải thích được: nhãn/split, capsule/routing/loss, checkpoint, metric và một ảnh dự đoán sai.
- [ ] Cập nhật tiến độ và thống nhất các ví dụ với phạm vi một hoặc hai chữ số, không xét thứ tự khi có hai nhãn.

Bằng chứng: hướng dẫn tái lập, báo cáo và buổi bàn giao trong đó từng người chạy luồng nhỏ.

## 5. Cách kết hợp để ai cũng hiểu hệ thống

- Hai buổi 45–60 phút mỗi tuần: một buổi cùng đọc/chạy code, một buổi tích hợp và xử lý vướng. Tính các buổi này vào ngân sách giờ, không cộng ngoài kế hoạch.
- Mỗi tuần đổi người điều khiển notebook khi trình diễn; owner giải thích, người kia chạy và đặt câu hỏi.
- Review vòng: doonipon → dữ liệu; Quỳnh Anh → model/metric; Taho → train/resume. Review lỗi cụ thể, lưu kết quả chạy.
- Mỗi người thực hiện ít nhất một thay đổi hoặc kiểm tra ở phần ngoài trách nhiệm chính.
- Cuối tuần xem giờ thực tế, lỗi chặn và khối lượng còn lại. Nếu một người vượt tải, chuyển việc kèm hướng dẫn, không chỉ giao thêm review.

Nếu chậm, giảm số seed/cấu hình trước; giữ dữ liệu đúng, CapsNet train thật, đánh giá, demo và báo cáo. P06-C là web demo Gradio đã được lập kế hoạch; không mở rộng web ngoài phạm vi P06-C hoặc thêm so sánh mới vào tuần cuối.

## Cập nhật trạng thái khi bàn giao

Phân công và deadline ở trên lưu lịch sử kế hoạch. Xem [trạng thái Issue và nghiệm thu](FINAL_STATUS.md) và [evidence cuối](evidence/final/README.md). Streamlit E2 là giao diện sản phẩm chính thức sau khi PR #40 được merge. Lịch và checklist Gradio ở trên ghi lại phạm vi ban đầu. Xem [biên bản bàn giao](evidence/FINAL_HANDOFF_20261211.md) để đối chiếu checklist theo phiên bản cuối.
