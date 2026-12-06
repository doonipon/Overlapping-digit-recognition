# E1 — thiết kế dữ liệu và huấn luyện độc lập

Bổ sung review 03/12/2026: xem [QA_POLICY.md](QA_POLICY.md) cho contact sheet có ID, bảng Human QA, phân tích layer và benchmark tăng dần. Các trạng thái Human QA vẫn pending; max_overlap và dữ liệu pilot giữ nguyên. Notebook/schema nay được kiểm bằng nbformat; không dùng kết quả compile thay cho schema validation.

Kết quả thực thi, mẫu ưu tiên và dự báo thời gian: [QA_FINDINGS.md](QA_FINDINGS.md).

Ngày audit: 02/12/2026. Đây là **đề xuất thí nghiệm**, không phải thay đổi hợp đồng sản phẩm hay kết quả huấn luyện. Baseline Git: `74b8c224cbfb15197ee2cd04374e31bd4368a51a`; mapping: `62a73751767c026b6b163226072d9e9fa7381a13`. Không sửa P02/P04/P05/P06, E0, E1-A hoặc website.

## Audit code và bằng chứng

- Generator P02 dùng MNIST 28×28, canvas 36×36, `sum_clip`, mask >0,1. Overlap = giao / diện tích mask nhỏ hơn; none=0, low=(0;0,15], medium=(0,15;0,35], high>0,35. Không có augmentation trong generator E0.
- P06-A REAL dùng invert auto, global background, noise floor 0,025, threshold 0,08, crop/resize nội dung 28 rồi padding 36. E0 synthetic không qua cùng phép chuẩn hóa này. E1 giữ nguyên preprocessing REAL, chỉ thử thay đổi dữ liệu train.
- E0 ZIP khóa SHA-256 `21f24d11f8603d8e15c0af4b39342e57476cc4a3d0f52cdc7633575bd4d06868`: 32.500 train, 3.250 validation. Chỉ giải mã hai split này. Không mở `test.jsonl`, synthetic-test PNG hay real-test TH. Registry có ID test là metadata phân chia nguồn, không phải dữ liệu test dùng tuning.
- E0 report trong repository ghi validation 1.982/3.250 = 60,9846%, digit-count 3.129/3.250 = 96,2769%. Đã tái chạy độc lập cùng kết quả. Không dùng con số 59,98% từ trao đổi trước thay cho artifact thực tế.
- E0 real-dev đã tái chạy bằng checkpoint khóa: 40/100 toàn nhãn, 71/100 digit-count. Đây là baseline chẩn đoán, không phải kết quả E1. Checkpoint E0 SHA `71b96182adb268eb5da52c9b8ac05494f2767a98e9efb4fe10c3a3c194c0a553`; training source `832bdb0c6e29f13576785b2aececb5a56be081de`.
- Validation E0 pairs có none/low/medium/high = 14/95/977/1.664: phân bố nghiêng về overlap cao. Report lịch sử ghi train-val gap 7,87 điểm % ở epoch 5 và 24,82 ở epoch 9. Không suy ra augmentation chắc chắn chữa được lỗi.
- P06 config khóa SHA `08e87cb3f00d3b2694dc888c079bc372f60115986d156dbd4a370dd30a0f9430`; real-dev Manifest SHA `b6f01f7bcdfcfd13f174a80953791c52b2deb3434a014a6e8fa821c4ad36c977`. Loader chỉ nhận đúng 100 QA/PH, kiểm hash ảnh và split lock; không đọc TH.

Thống kê cùng threshold 0,1, sau preprocessing REAL chính thức: bbox trung vị synthetic train single 16×20, different 20×23, repeated 20×22; real-dev single 20×28, different 28×25, repeated 23,5×21,5. Foreground trung vị synthetic 135/228/228 pixel, real 151/193/151. Pilot E1 150/277/265: pair có extent lớn hơn nhưng mật độ vẫn cao; single còn chênh chiều cao. Các JSON geometry có P10/P50/P90, centroid theo split/group. Đây là bằng chứng domain shift, **không chứng minh quan hệ nhân quả**, chưa có human QA E1.

## Nguồn, quyền sử dụng và split

Xem `sources.json`. MNIST lấy từ dữ liệu gốc đã được dự án cho phép dùng nội bộ; kiểm MD5 gzip chính thức, header IDX và nhãn. Không suy diễn license dataset từ license phần mềm/mirror, không phân phối dataset trong bundle.

EMNIST Digits ưu tiên tiếp theo nhưng **BLOCKED**, mặc định tắt. NIST công bố 280.000 ảnh Digits, định dạng IDX; TFDS ghi cần transpose ảnh raw để đúng hướng. Không transpose lại export đã sửa hướng. Cần montage orientation có người xác nhận, raw hashes, writer-origin map và split map trước augmentation. Quyền được bản ghi nhà xuất bản WSU mô tả CC BY-ND 4.0; license cho phép tạo bản biến đổi nhưng hạn chế chia sẻ bản biến đổi. Chưa kết luận quyền phân phối ảnh augmentation/montage; không tải hoặc chia sẻ EMNIST trong lượt này. Cần xác minh điều khoản đúng gói nguồn và phạm vi dùng nội bộ trước khi bật.

MNIST IDX không có writer ID. Registry E0 giữ 54.000/6.000 nguồn train/val và test độc lập, nhưng **không phải bằng chứng writer-disjoint**. Không thể tự chế writer ID. Huấn luyện lớn bị chặn nếu owner chưa chấp nhận giới hạn này trong approval theo Manifest hash. Nếu writer-disjoint tuyệt đối là bắt buộc, phải bổ sung nguồn writer metadata trước khi train.

EMNIST có nguồn gốc NIST19 nên có nguy cơ trùng MNIST: adapter kiểm exact pixel và crop-normalized glyph hash, quarantine nguồn train trùng val, fail nếu trùng nội dung nhưng khác label; writer group phải không cắt split. Để dùng EMNIST cần fingerprint index holdout đã khóa, không dùng nhãn/test để tuning. Near-duplicate và writer liên dataset chưa biết vẫn NOT VERIFIED. Loader EMNIST đã có gate/test fixture, **chưa được nối vào CLI tạo dữ liệu lớn**; không tuyên bố đã tích hợp dữ liệu thật. USPS bị loại cho tới khi license và chất lượng được xác minh.

Nguồn tham khảo: [NIST EMNIST](https://www.nist.gov/itl/products-and-services/emnist-dataset), [TFDS orientation](https://www.tensorflow.org/datasets/catalog/emnist), [WSU rights record](https://researchdata.edu.au/extended-mnist-emnist-dataset/2368050), [CC BY-ND](https://creativecommons.org/licenses/by-nd/4.0/legalcode.en), [MNIST mirror](https://github.com/cvdfoundation/mnist), [USPS mirror](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass.html).

## Pipeline và schema thí nghiệm

1. Khóa nguồn/split trước augmentation. Kiểm hash E0 ZIP và từng PNG train/val, registry, nguồn canonical và nhãn. Val E0 giữ nguyên byte; không sinh lại validation.
2. 10 lớp single × 1.000 + 55 lớp pair × 2.000 = **120.000 train**, gồm 90.000 different và 20.000 repeated. Repeated dùng hai source ID khác nhau. Seed model/shuffle 42, generation 4201, RNG từng sample độc lập.
3. Giữ khoảng 25% ảnh clean theo hash sample ID; không cam kết đúng 25% từng lớp. Augment từng glyph: rotation ±12°, scale 0,85–1,15, translation tối đa 3 pixel, morphology nhẹ 3×3, elastic displacement 0,6 pixel, contrast 0,9–1,1, noise std 0,01. Place trên 36×36, ghép sum_clip. Reject rỗng/cắt nét/biến đổi diện tích hoặc components quá mạnh; các gate số học **không bảo đảm nhãn còn đọc được**, cần human QA.
4. Mask threshold 0,1 trước noise/contrast; PNG uint8 rint. Với stratified bật, mỗi lớp pair chia đều bốn bin; reject overlap >0,9 theo đề xuất tránh cặp gần che kín. Giới hạn 256 attempts/mẫu, ghi histogram lý do và failure; thiếu quota => INCOMPLETE, không ép bin hoặc đổi nhãn.
5. Mỗi dòng lưu source IDs, seeds, offsets, augmented flag, photo seed, overlap, label/class, pixel/PNG hash. `reconstruct()` tái tạo trực tiếp pixel và kiểm metadata, không chỉ so sánh chuỗi hash.

`e1-experiment-v1` là Manifest **riêng trong sandbox**, không thay schema DATA.md/P02. Trường labels/class_id/digit_count được đối chiếu mapping hiện có; metadata augmentation/provenance riêng. `label_status=pending` thể hiện chưa có QA E1; không đưa vào production loader dưới danh nghĩa Manifest v1 đã verified. Train thử nghiệm yêu cầu approval bên ngoài gồm `manifest_sha256`, `human_data_qa_pass=true`, `mnist_writer_limitation_accepted=true`. Không có approval tự sinh.

## Pilot đã thực thi và giới hạn

Pilot divisor 500: **240 ảnh**, 20 single, 180 different, 40 repeated; đủ 65 lớp; pair mỗi bin 55. 62 clean, 178 augmented; 1.936 attempts. Tỷ lệ reject khoảng 87,60%, cần benchmark sinh dữ liệu lớn trước khi cấp quota. Đã tái tạo từng PNG/pixel 240/240, kiểm hash 35.750 ảnh E0 train/val, geometry 100 real-dev. Chạy lặp lại so Manifest/PNG để kiểm determinism. Montage cần owner xem; không ghi human QA PASS.

Tất cả logs, ảnh, JSON report, checkpoint và ZIP nguồn nằm ngoài Git. Bundle chỉ chứa source whitelist, config, tests và tài liệu; không chứa dataset, Secrets hoặc checkpoint. Notebook mặc định pilot, không tự chạy train CPU.

## Ablation và cấu hình đầu tiên đề xuất

| Run | Thay đổi so với control | Trạng thái |
|---|---|---|
| E0 | checkpoint/data/val khóa, không train lại | đã rerun inference baseline |
| C0 | MNIST 120k clean, không stratify, max_overlap=1 | NOT RUN, control cùng quy mô |
| C1 | C0 + augmentation, clean fraction 0,25 | đề xuất train E1 đầu tiên |
| C2 | C1 + EMNIST sau tất cả gate | BLOCKED nguồn/quyền/writer |
| C3 | C1 + overlap stratified, max_overlap=0,9 | pilot kết hợp hiện tại; chưa chứng minh hiệu quả riêng |
| C4 | config mới AdamW hoặc plateau scheduler | NOT RUN, chỉ sau kết quả validation |

Giữ cùng registry, 120k quota lớp, validation, seed và ngân sách khi so C0/C1/C3. `config.json` hiện là pilot C3 feasibility, **không tự nhận là ablation cô lập**. Để chạy C1, tạo config ngoài Git với experiment/run ID mới, `overlap_stratified=false`, `max_overlap=1`; không sửa E0. Train từ đầu: CapsNet 65 lớp, MarginLoss chính thức, Adam lr=0,001, weight_decay=1e-5, batch=8, FP32, tối đa 20 epoch, patience=4, min_delta=0; scheduler none. Các giá trị là đề xuất, không phải owner đã khóa.

Chọn best chỉ theo synthetic validation all-label; hòa giữ best trước. Report all-label/digit-count, confusion 65×65 và 1↔2, từng lớp/nhóm/overlap, train-val gap, latency, environment, hashes. Real-dev chỉ chạy sau chọn best, không chọn epoch hoặc tuning lặp bằng real-dev. Không đo accuracy test trong notebook.

## Tài nguyên và Kaggle

- 120k uint8 raw 36×36: 155,52 MB; nếu giữ float32: 622,08 MB. PNG+JSON+source caches và checkpoint cần đo thực tế, dự trù 0,3–1 GB dữ liệu và ít nhất 3 GiB disk trống; đây là ước lượng, không phải quota Kaggle đã xác minh.
- Report E0 lịch sử: T4 688,13s/9 epoch/32.500 train; scale tuyến tính lên 120k×20 khoảng 94 phút chưa tính overhead/val. Budget đề xuất 7.200s, dừng ở batch boundary; không lưu checkpoint nửa epoch. Không cam kết thời gian/accuracy.
- Một T4 trước: 2 warmup + 10 measured optimizer steps, median batch, peak CUDA allocated/reserved, forecast epoch. Model được khởi tạo lại seed42 sau benchmark. Chưa chạy CUDA/Kaggle; quota tài khoản và RAM Linux NOT VERIFIED.
- Chỉ CUDA0, không DDP. Chỉ cân nhắc 2 T4 sau benchmark nếu cần; phải giữ global batch và tạo run/config mới. Không có DDP implementation trong bản này.
- Resume lưu model/Adam/scheduler/Python+NumPy+Torch CPU+CUDA0 RNG/patience/history. Cần đúng run ID, config/source hash và best/last. CPU unit test chỉ chứng minh tiny model fixture; **resume CapsNet trên Kaggle chưa chạy**. Determinism cross-device/version không được cam kết.

## Lệnh local và notebook

Từ root worktree, dùng environment dự án, `PYTHONPATH=src;.` trên Windows hoặc `src:.` trên Linux:

```powershell
$env:PYTHONPATH="$PWD\src;$PWD"
..\Overlap_Digits\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_e1_pipeline.py -v
..\Overlap_Digits\.venv\Scripts\python.exe -B -m experiments.e1.run --mnist-root <MNIST/raw> --e0-zip <dataset-39000-v1.zip> --real-dev <real-v2> --output <new-output> --divisor 500
..\Overlap_Digits\.venv\Scripts\python.exe -B -m experiments.e1.build_bundle --output <new-code-bundle>
```

Kaggle: mở `E1_Kaggle.ipynb`, attach ZIP source/private MNIST train/E0 ZIP đúng hash, sửa đường dẫn ở cell cấu hình; chạy pilot trước và xem montage. Sau owner QA, chọn một T4, benchmark trước; full train cần FULL_DATASET và approval gắn full Manifest hash. Không cấp Secrets/token trong notebook. `MODE=resume` copy artifact cũ sang session mới, giữ run ID và kiểm best/last hashes; không ghi đè phiên trước. Download output riêng tư trước khi kết thúc runtime.

E0/E1 evaluation CLI: `python -m experiments.e1.evaluate_synthetic --checkpoint <best.pt> --e0-zip <ZIP> --output <new-dir> [--e0]`; real diagnostic: `python -m experiments.e1.evaluate_real --checkpoint <best.pt> --real-dev <real-v2> --output <new-dir> [--e0]`. Không thay đường dẫn bằng real-test. Mọi run mới có directory/run ID riêng.

## Gate trước train lớn

- Owner review thiết kế/config và montage E1; chấp nhận giới hạn writer hoặc cung cấp metadata cần thiết.
- Tạo đủ 120k, kiểm toàn bộ replay/hash/leakage; chưa chạy quy mô này, không ngoại suy PASS pilot thành PASS full.
- Benchmark một T4 trong quota thực tế; kiểm actual CUDA training/resume/early stop và Linux environment.
- EMNIST/USPS vẫn chưa đủ điều kiện, không phải blocker cho pilot MNIST nhưng không được tuyên bố đã bổ sung nguồn.
- Không cam kết accuracy. Chưa có checkpoint E1, training hoặc accuracy E1; READY cho review pilot/notebook, **chưa READY cho train lớn không giám sát**.
