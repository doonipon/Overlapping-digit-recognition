# Chuẩn bị sinh 120.000 ảnh E1 trên CPU

> Ghi chép lịch sử trước khi chạy 120k. Dataset cuối đã COMPLETE; xem [bàn giao huấn luyện](../../docs/TRAINING.md) và [audit](../../docs/evidence/final/provenance/data_audit.json).

Phạm vi: **chuẩn bị và kiểm thử nhỏ, chưa sinh 120k, chưa training**. Pilot, GPU benchmark và Human QA 240 ảnh được giữ riêng; không coi chúng là bằng chứng chất lượng của toàn bộ dataset chưa tồn tại.

## Cấu hình giữ nguyên

- Config canonical JSON SHA-256: `0bb7762ce5047aec1f9b027f00814c7e5f302131932713df8037eae422c3529a`. File source `config.json` giữ nguyên định dạng có SHA-256 `29ce4a20a3a813d3e8be8a5485e7b84548b66a6d287a31846df816bb02fbeabc`; không gộp hai loại hash.
- 65 lớp chính thức; MNIST-only. EMNIST/USPS không được bật trong lần chạy này.
- 10 lớp đơn × 1.000 = 10.000; 45 lớp đôi khác × 2.000 = 90.000; 10 lớp đôi trùng × 2.000 = 20.000. Tổng 120.000 ảnh train.
- Mỗi lớp đôi có 500 ảnh/bin none, low, medium, high; tổng mỗi bin 27.500. Ảnh đơn có overlap=null, không cộng vào bin none.
- Dùng trực tiếp P02 `get_overlap_bin`: none=0; low=(0,0.15]; medium=(0.15,0.35]; high>0.35, cap hiện tại 0.9. Mask sạch sau augmentation, trước photometric, threshold 0.1.
- `generation_seed=4201`, model/shuffle seed 42 dành cho training sau này. Mỗi class/index có RNG độc lập. Khoảng 25% clean theo seed%100, không ép đúng 25% mỗi lớp; phần còn lại giữ nguyên augmentation đã duyệt.
- Rotation ±12°, scale 0.85–1.15, translation 3px, elastic 0.6px, stroke filters `[1,1,1,3,-3]`, contrast 0.9–1.1, noise std=0.01. Canvas 36×36, grayscale uint8, sum_clip cho ảnh đôi.
- 256 attempts/mẫu. Giữ nguyên các draw RNG và mọi đường thành công cũ. Chỉ khi attempt cuối sai overlap bin (đã qua gate patch và cap), tìm vị trí hữu hạn trên đúng hai patch, không đổi source/seed/augmentation. Chọn minimum-L1 so với offsets gốc, tie-break `(x1,y1,x2,y2)`. Không có nghiệm: dừng INCOMPLETE/INTERRUPTED; không đổi seed, bin, nhãn, cap hoặc tự sinh bù bằng ID khác.

## Thay đổi kỹ thuật tối thiểu

`pipeline.generate` thêm cursor start/stop, callback và chế độ không giữ ảnh/record trong RAM. Đường mặc định vẫn như trước. Cursor chỉ chọn class/index toàn cục, không thêm draw RNG hoặc đổi thuật toán.

`full_generation.py` ghi từng mẫu, replay từng pixel và kiểm tra PNG SHA trước khi commit SQLite journal. Không tạo model hoặc optimizer. Bộ nhớ không tăng tuyến tính theo 120k ảnh; chỉ có nguồn MNIST, audit/pools, 120k khóa class/index và một ảnh đang xử lý. Tất cả output tách khỏi E0.

## Nguồn dữ liệu và bảo vệ test

1. E0 ZIP gốc SHA-256 `21f24d11f8603d8e15c0af4b39342e57476cc4a3d0f52cdc7633575bd4d06868`, hoặc thư mục đã giải nén với **toàn bộ file set/payload hash và dataset_lock đúng pin**. Không coi thư mục là đã xác minh hash ZIP.
2. MNIST IDX train nguyên bản: images SHA `ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db`; labels SHA `65a50cbbf4e906d70832878ad85ccda5333a97f0f4c3dd2ef09a8a9eef7101c5`. Code đối chiếu bằng hằng số chính thức trong `inputs.MNIST_RAW`.
3. Registry E0 54.000 train / 6.000 val / 10.000 test. Chỉ nguồn train sau audit pixel/glyph collision với val được dùng để sinh. Không mở MNIST t10k; không đọc real-test hoặc dùng real-dev để chọn mẫu.
4. E0Reader kiểm hash byte toàn bộ payload E0 để xác minh nguồn; **không decode ảnh synthetic test, không dùng test labels/metrics để tuning**. Chỉ đọc Manifest train/val và nguồn MNIST train. Validation E0 giữ nguyên bên ngoài dataset mới, khóa bởi dataset_lock; không sao chép hoặc regenerate val.
5. MNIST không có writer ID: không tuyên bố writer-disjoint. Near-duplicate và duplicate với pixel test không được kiểm chứng chỉ bằng registry; giữ nguyên giới hạn audit hiện có, không truy cập test để tự bổ sung kiểm tra. Approval training theo Manifest mới và quyết định về giới hạn writer vẫn tách riêng.

## Output và checksum

Đường dẫn đề xuất: `output/e1-120000-v1-<UTC>-<suffix>/` trên ổ local NTFS/ext4 còn đủ chỗ. Tránh cloud-sync/network filesystem trong lúc ghi journal. Thư mục `output/` đã Git-ignore. Không ghi đè dataset/run cũ.

- `config.json`, `run_identity.json`: config, hashes source/input, runtime và probe PNG encoder; resume phải khớp tuyệt đối.
- `images/<sample_id>.png`: mỗi ảnh một file, tên theo class/index cố định.
- `journal.sqlite3`: position liên tục, ID duy nhất, record, sampling stats và SHA pixel; SQLite `synchronous=FULL`.
- `state.json`: RUNNING/INCOMPLETE/INTERRUPTED/COMPLETE và số đã commit; khi resume, journal là nguồn quyết định cursor, không tin số đếm cache trong state.
- Chỉ sau đủ quota: `manifest.jsonl`, `sampling.jsonl`, `report.json`, `hashes.json`. Manifest chứa SHA từng PNG; hash index khóa metadata và journal. `state.json` khóa SHA report. Không báo PASS từ Manifest đang ghi dở.
- Giữ stdout/stderr riêng ngoài run directory (ví dụ `<run>.log`) để không lẫn file bất ngờ vào dataset. Sau COMPLETE, backup toàn thư mục sang ổ/Drive riêng, đọc lại và so sánh hash; không nén trong lúc đang chạy. ZIP/backup SHA được ghi trong evidence riêng khi thực sự tạo.

## Resume và gián đoạn

### Bản sửa placement sau run BLOCKED 10.040 ảnh

Policy `legacy-first-last-attempt-minimum-L1-v1` nằm trong `placement.py`. Solver chỉ duyệt tối đa4.489 relative displacements; kiểm bin bằng hàm P02, cap0,9 và margin1/canvas36. Không thêm RNG draw, không sửa patch và không nới điều kiện. Fallback không chạy cho lỗi foreground, same-source, cap hoặc một lần mismatch trước attempt cuối. Mọi kết quả vẫn qua renderer và replay gốc. Provenance nằm ở `sampling.jsonl`/journal `placement_fallback`, không thêm field Manifest; report ghi policy và số fallback. Retry tương lai vẫn có thể dừng nếu candidate cuối không có nghiệm, không cam kết sẽ luôn đủ quota.

Source identity mới bỏ đúng3 trường đo thời gian E0 (`listing_seconds`, `hash_seconds`, `total_seconds`). Chúng thay đổi mỗi preflight và không phải identity dữ liệu; tất cả hash, file count, gates, format, runtime, nguồn và encoder probe vẫn bắt buộc khớp. E0Reader vẫn cung cấp số đo thô để lưu evidence riêng. Không sửa identity của run cũ.

`migration_review.assess` chỉ đọc: cần pin SHA-256 checksum index ngoài run; kiểm file set/hash, SQLite, mọi row/PNG/pixel replay, identity input/config/runtime/encoder và tập source thay đổi được phép. Nó không sửa/copy dữ liệu, không tạo identity mới và không gọi resume. Chỉ được chuẩn hóa3 trường timing đã nêu khi đối chiếu identity legacy; source/geometry/numeric/model khác ngoài phạm vi bị từ chối.

Run cũ `e1-120000-v1-20261203T134332Z-dfd2b7fe` phải giữ nguyên. Code mới **không thể** resume trực tiếp run này vì source hash khác. Công cụ `migrate.py` đã triển khai staging/publish cho run mới, nhưng **mới kiểm thử trên fixture/bản sao nhỏ; chưa áp dụng run thật**. Nó xác minh prefix, copy byte-for-byte PNG/journal/config, tạo identity mới từ input đã kiểm chứng/source mới, lưu hash parent/target/checksum index bên ngoài dataset; không sửa identity cũ để qua gate. Sau migration vẫn cần lệnh resume riêng và quyền thực thi riêng.

### Công cụ migration và cổng publish

- CLI `python -B -m experiments.e1.migrate` bắt buộc chỉ rõ source, destination mới, evidence mới, checksum-index ngoài dataset, expected-index-sha256, MNIST root và E0 input. **Không có `--apply` thì chỉ assessment, không copy/publish/resume.** Không có chế độ force hoặc overwrite.
- Apply lấy OS lock trên `.run.lock` đã tồn tại bằng file descriptor **rb**, không tạo hoặc ghi lock ở parent. Source/destination/evidence phải disjoint; junction/symlink, thư mục đích/evidence đã tồn tại và file set lạ bị từ chối.
- Check SHA pin, full payload, journal/config, identity, input/runtime và replay prefix. Source changes chỉ được phép trong pipeline/full_generation/placement/migration_review/migrate; các module khác không được thay.
- Staging riêng cùng parent/volume với destination. Copy có flush/fsync và kiểm từng SHA. Không copy identity cũ rồi sửa: identity/state mới được tạo cho run mới; state vẫn INCOMPLETE, committed đúng prefix. Bản identity/state/checksum parent nguyên gốc được lưu bên ngoài dataset.
- Trước publish: kiểm toàn bộ staging checksum, identity, SQLite integrity/count/unique/prefix, rồi chạy lại assessment parent và current source để phát hiện drift trong lúc copy. Bytes staging trùng dữ liệu parent đã replay nên giữ đúng pixel/record; không chỉ so sánh hai chuỗi hash tự khai.
- Publish bằng atomic no-replace rename; target được tiến trình khác tạo trước publish cũng không bị ghi đè. Windows đã kiểm thử. Linux dùng renameat2(RENAME_NOREPLACE), **NOT RUN trên Linux**; kernel/libc không hỗ trợ thì dừng, không fallback sang rename có thể overwrite.
- Receipt: PREPARING → COPYING → VERIFIED_PENDING_PUBLISH → PUBLISHED. PUBLISHED chỉ xác nhận migration prefix, **không phải dataset COMPLETE**, không tự sinh ảnh/train/resume.
- Lỗi trước publish: chỉ rollback staging nonce do tool vừa tạo, xác minh resolved path trước recursive cleanup; evidence ABORTED được giữ. Không xóa source/target. Cleanup không an toàn hoặc bị khóa thì quarantine staging, ghi rõ thay vì xóa cưỡng bức.
- Lỗi sau publish: giữ target, ghi PUBLISHED_NEEDS_REVIEW; không xóa hoặc tự resume. Nếu không thể ghi receipt do lỗi ổ đĩa, giữ evidence VERIFIED_PENDING_PUBLISH và target/staging để kiểm tra thủ công. Chưa thử power loss/hard kill thật, network filesystem hoặc crash durability của phần cứng; file fsync không phải cam kết chống mọi mất điện.
- Evidence ngoài dataset: migration-receipt.json, parent-run-identity.json, parent-state.json, parent-checksums.json, copied-checksums.json, published-prefix-checksums.json, assessment.json, migration-evidence-hashes.json. Checksum prefix ghi thời điểm publish; journal/state sẽ thay đổi nếu resume sau này, không được dùng index cũ như checksum full dataset sau resume.

Regression migration: `PYTHONPATH=src;. python -B -m unittest discover -s tests -p test_e1_migrate.py -v`. Fixtures dùng glyph giả có ghi rõ, source identity legacy giả lập; không coi test này là bằng chứng đã migration MNIST thật. Test thành công, lỗi copy/KeyboardInterrupt, sai checksum/identity, lock, publish race, tamper staging, rollback/quarantine và resume fixture nhỏ đều tách khỏi run thật.

Regression mẫu lỗi và các bin: `PYTHONPATH=src;. python -B -m unittest discover -s tests -p test_e1_placement.py -v`. Test MNIST thật có điều kiện artifact nguyên bản; thiếu artifact phải SKIP rõ, không thay bằng fixture rồi ghi PASS. Kiểm chứng10.040 prefix thực tế và assessment read-only nằm trong `output/e1-placement-fix-20261203-211736/`.

- Một writer/run: khóa OS (Windows msvcrt, Linux flock) tự nhả khi process chết; không xóa lock theo PID suy đoán.
- Trình tự mỗi mẫu: encode/replay → ghi file tạm cùng volume, flush/fsync → publish PNG → commit journal. Chỉ tăng cursor sau transaction.
- Chết trước publish: file tạm riêng được giữ, không coi là ảnh đã commit. Chết sau PNG nhưng trước transaction: chỉ chấp nhận đúng một PNG mồ côi ở cursor kế tiếp, và chỉ sử dụng khi bytes bằng kết quả sinh lại. Không ghi đè orphan sai.
- Resume xác minh lại input đầy đủ, source/config/runtime/encoder, SQLite integrity, mọi row/PNG/pixel đã commit, quota prefix và file set. Thiếu ảnh, DB gap, source/config khác, checksum sai hoặc ảnh lạ: từ chối, không xóa/sửa evidence để PASS.
- Resume replay toàn prefix nên mất thời gian tỷ lệ với số mẫu đã hoàn tất; không phải resume tức thì. Không đổi NumPy/Pillow/Python/source giữa các phiên. Nếu cần chuyển runtime, thiết kế migration riêng sau review, không tự chấp nhận cache cũ.
- Ctrl+C/lỗi I/O/rejection ghi INTERRUPTED và giữ commit hợp lệ. Hard kill có thể để state cũ nhưng OS lock được nhả và journal được kiểm tra lại. Test mô phỏng các cửa sổ gián đoạn; chưa thử cắt điện/hỏng ổ thật. Độ bền fsync phụ thuộc filesystem/hardware.
- Disk: preflight ít nhất 2 GiB trống; kiểm tra mỗi 1.000 mẫu, dừng khi còn dưới 1 GiB. Lỗi giữa hai lần kiểm tra vẫn dừng, không tạo PASS. Nên dành **5 GiB** cho output, log, file tạm và một bản backup, ngoài input E0 có sẵn.

## Tài nguyên dự kiến

Số đo cuối và forecast lưu trong evidence `output/e1-120k-preparation-20261203-202446/final/cpu-readiness.json`. Đây là Windows CPU với backend reference hiện tại; không dùng tốc độ Torch geometry cũ làm cam kết.

Số đo thực tế Python 3.12.16 / NumPy 2.5.4: preflight 21,63s; sinh batch 240 ảnh 39,75s; ghi 100 ảnh 28,52s và resume + verify + ghi 140 ảnh 44,13s. Cả hai cộng 72,65s. Ngoại suy 120k: khoảng **5,52 giờ generation-only**, **10,09 giờ gồm replay/journal/I/O**. Dự trù thực tế **10–15 giờ CPU**, không phải timeout hoặc cam kết. RAM cuối 286,78 MiB RSS, peak 509,17 MiB. Pilot có 181.994 byte PNG, tổng output/journal khoảng 762.472 byte; ngoại suy dung lượng logic khoảng 364 MiB, chưa tính allocation nhỏ lẻ, filesystem, file tạm, logs/backup hoặc khác biệt phân bố full. Không dùng con số logic này để chỉ dành đúng 364 MiB ổ trống.

Ước lượng tuyến tính từ 240 ảnh chỉ là dự báo, gồm chi phí source audit, replay và SQLite I/O. 120k có thể có rejection đuôi dài/chạm giới hạn; tốc độ disk và antivirus cũng khác. Dành phiên CPU dài nhiều giờ, cho phép resume, không dùng ngân sách GPU training 7.200s làm timeout sinh dữ liệu.

RAM: source audit/pools là phần lớn, không phải ảnh đầu ra; dự kiến dưới khoảng 1 GiB theo smoke nhỏ nhưng chưa đo 120k. Đề xuất ít nhất 2 GiB RAM khả dụng và máy 4–8 GiB RAM. Linux available RAM thấp hơn 512 MiB bị chặn; Windows không có probe available RAM trong helper hiện tại nên cần kiểm tra Task Manager, không báo số giả. Dung lượng logic phải cộng allocation 4 KiB/file (120k PNG ít nhất khoảng 469 MiB allocation), journal/Manifest và backup. Chưa chứng minh peak RAM/disk quy mô đầy đủ.

## Lệnh đề xuất — CHƯA CHẠY 120k

Từ worktree E1, PowerShell. Input paths dưới đây là artifact đã xác minh đang tồn tại; trước phiên dài cần giữ ổn định, không dọn thư mục Temp chứa chúng. Có thể chuyển sang vùng input riêng nhưng phải qua cùng hash gates.

```powershell
$env:PYTHONPATH = "$PWD\src;$PWD"
$py = '..\Overlap_Digits\.venv\Scripts\python.exe'
$mnist = "$env:TEMP\e1-direct-inputs-9bab55892e\cpu-session-final\cpu\mnist-descriptor\mnist-input.json"
$e0 = "$env:TEMP\e1-unpacked-inputs-74c4e6af91\input\dataset-39000-v1"
$run = Join-Path $PWD ('output\e1-120000-v1-' + [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ'))

# Chỉ preflight; không tạo ảnh, không tạo run directory.
& $py -B -m experiments.e1.full_generation --mnist-root $mnist --e0-input $e0 --output $run

# CHỈ chạy sau khi kế hoạch được review/cho phép sinh 120k:
& $py -B -m experiments.e1.full_generation --mnist-root $mnist --e0-input $e0 --output $run --generate *> "$run.log"

# Khi gián đoạn: giữ chính xác $run cũ, không tạo tên mới.
& $py -B -m experiments.e1.full_generation --mnist-root $mnist --e0-input $e0 --output $run --generate --resume *> "$run.resume-01.log"
```

Không có `--generate` thì chỉ preflight. `--stop-after` dành cho thử ngắt nhỏ, không làm giảm requested quota hoặc cho phép PASS subset như full dataset. `--divisor 500` chỉ pilot 240; dataset 120k dùng mặc định divisor=1.

## Cổng nghiệm thu sau khi sinh

- COMPLETE, đủ 120k ID/PNG/row duy nhất, đúng 65 class và quota trên; đủ 500 ảnh/bin/lớp pair, không đổi bin sau rejection.
- Từng PNG L/36×36, range uint8, mapping/labels/count/seed/offset và overlap khớp; SHA container và replay pixel exact, không tolerance. Mỗi row được replay trước commit; resume replay lại prefix, finalize kiểm hash toàn PNG.
- Toàn bộ source ID thuộc train được phép sau audit; không val/test source leakage; val E0 giữ nguyên hash. Giữ giới hạn writer/near-duplicate đã công bố.
- Lưu attempts/rejection và mọi failure; không drop/hạ quota. Report sampling và augmentation là số thực tế, không ép tỷ lệ để làm đẹp.
- Full dataset giữ `label_status=pending`; không tự nâng thành verified vì Human QA của pilot. Nếu cần lọc/đổi chính sách hoặc approval cho training: review riêng trên Manifest full mới, không tự tuning và không tự train.
- Backup + đọc lại checksum thực tế, source/environment/provenance đầy đủ, regression PASS. Chưa có các kết quả full này trong lượt chuẩn bị.
