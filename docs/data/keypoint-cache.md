# Cache keypoint VieSign (SN-006, SN-008, SN-009)

Trích ngày 24/12/2026 bằng `scripts/extract_batch.py`, chỉ ghi số tổng hợp. Cache nằm ở `D:/signora-derived/keypoints`, ngoài Git, vì là dữ liệu dẫn xuất từ người thật.

## Kết quả

Trích đủ 7.604/7.604 clip có nhãn và đã gán signer, không clip nào lỗi. Không trích 2.889 tệp thiếu nhãn và 60 clip chưa gán signer.

| Tập | Dòng | Clip | Signer | Frame | Giờ | Dung lượng (MB) | Lỗi | ms/frame trung vị / p95 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| train | SI447 | 2.344 | 25 | 197.073 | 1,99 | 1.239,8 | 0 | 29,0 / 38,6 |
| train | excluded | 1.890 | – | 169.026 | 1,67 | 1.084,5 | 0 | 26,2 / 31,6 |
| val | SI447 | 1.021 | 13 | 85.808 | 0,86 | 548,8 | 0 | 24,5 / 29,5 |
| val | excluded | 949 | – | 99.827 | 0,94 | 672,9 | 0 | 27,9 / 29,9 |
| test | SI447 | 887 | 12 | 96.035 | 0,99 | 640,8 | 0 | 24,8 / 27,9 |
| test | excluded | 513 | – | 49.809 | 0,52 | 326,6 | 0 | 25,3 / 28,4 |
| **Tổng** | | **7.604** | **50** | **697.578** | **6,95** | **4.513,4** | **0** | |

"excluded" là clip ngoài SI447 của cùng những người đó, nên signer chỉ đếm một lần cho mỗi tập. ms/frame là thời gian đọc và trích trong một tiến trình, khi 3–5 tiến trình chạy cùng lúc và máy còn việc khác; không phải độ trễ của app.

### Tỉ lệ mất điểm

Tính trên số frame.

| Tập | Dòng | Không thấy thân | Không thấy mặt | Không thấy tay nào | Không đủ hai tay | Điểm thân bị mask | Clip không có tay ở mọi frame |
|---|---|---:|---:|---:|---:|---:|---:|
| train | SI447 | 0,03% | 4,6% | 51,3% | 81,6% | 12,9% | 4 |
| train | excluded | 0,04% | 2,6% | 49,9% | 77,6% | 11,6% | 11 |
| val | SI447 | 0,02% | 4,0% | 43,6% | 70,9% | 10,0% | 4 |
| val | excluded | 0,07% | 1,0% | 25,1% | 42,5% | 4,3% | 0 |
| test | SI447 | 0,05% | 1,6% | 21,5% | 52,7% | 4,2% | 0 |
| test | excluded | 0,01% | 2,8% | 28,0% | 60,5% | 5,4% | 0 |

- "Không thấy tay" gồm cả frame tay để nghỉ hoặc ra ngoài khung và ký hiệu một tay, nên không phải tỉ lệ lỗi của MediaPipe. Chưa đo riêng phần bỏ sót (cần người xem tay).
- Tỉ lệ thấy tay ở test cao hơn train (78% so với 49% trên SI447). Đây là khác biệt giữa các nhóm video, cần nêu khi đọc kết quả. Số của test chỉ để báo độ phủ, không dùng để chọn hay chỉnh gì.
- 15 clip train và 4 clip val không có tay ở mọi frame. Chúng vẫn nằm trong cache; pipeline phải xử lý được chuỗi không có điểm tay.

## Quy tắc trích

- MediaPipe 1.2.3 HolisticLandmarker, chế độ VIDEO, frame chưa lật, tham số mặc định. Mỗi clip một landmarker mới nên không rò trạng thái. `extractor_version` là `mediapipe-1.2.3-holistic-video-1`.
- Điểm tay có mask True khi MediaPipe trả tay đó. Điểm thân cần thêm `visibility >= 0.5`, vì MediaPipe luôn ngoại suy đủ 33 điểm kể cả chỗ bị che hay ngoài khung. 0,5 là ngưỡng quy ước của MediaPipe, không chọn từ dữ liệu này. Điểm mask False có giá trị 0.
- Timestamp lấy từ decoder, frame đầu là 0. Thiếu, lùi hoặc nhảy quá 5 giây thì bù theo fps. Cả 7.604 clip dùng được timestamp của decoder.
- Model nạp bằng bộ đệm. MediaPipe chỉ dừng cứng ở thư mục có dấu khi nạp bằng `model_asset_path`, nên không cần đổi cwd. Bản `.exe` chưa kiểm ở đây.

## Bố cục

```
D:/signora-derived/keypoints/holistic-cache-v1/
  manifest-{train,val,test}.csv      một dòng mỗi clip: khoá, sha256 tệp cache, thống kê
  {train,val,test}/<video_id>.npz    meta, t_ms, pose, pose_visibility, pose_presence, pose_world,
                                     left_hand, right_hand, (left|right)_hand_world, face
```

- Khoá gồm sha256 video nguồn, `extractor_version`, sha256 model và `cache_schema`. Lệch bất kỳ phần nào thì không được coi là cache có sẵn.
- Đọc bằng `signora.keypoints.read_cache(path).arrays()`, trả `KeypointArrays` kp-v1 qua cùng hàm chiếu với đường camera. Khối không phát hiện được là NaN trong cache.
- Thư mục chia theo signer, không theo role của manifest. Chọn clip để học vẫn phải qua `ml.data.guards` ([manifests.md](manifests.md)).

## Đã kiểm

- `verify` đọc lại toàn bộ tệp, so sha256, khoá, số frame và thống kê với manifest: 4.234 train, 1.970 val, 1.400 test, tất cả đạt.
- Tập clip của mỗi phần khớp `inventory.csv`. SI447 có 25/13/12 signer. Giao signer và giao clip giữa ba tập bằng 0. Mọi clip trong ba manifest `evaluation-447`, `evaluation-subset`, `app-demo` và các pool âm đều có cache.
- Trích lại 12 clip train/val (6 MP4, 6 WebM) với số tiến trình khác: giống từng bit 12/12.
- Tay trái/phải: trên 320 clip train, cổ tay của khối tay gần cổ tay cùng bên của thân hơn ở 96,8% frame có tay trái và 99,2% frame có tay phải. Đây chỉ là kiểm nhất quán trong MediaPipe, không phát hiện được video gốc đã bị lật.

## Tái lập

```bash
python scripts/extract_batch.py benchmark --workers 4
python scripts/extract_batch.py run --partitions train,val --rows si447 --workers 4 --min-free-gb 6.5 --max-minutes 8
python scripts/extract_batch.py run --partitions train,val --rows excluded --workers 4 --min-free-gb 6.5 --max-minutes 8
python scripts/extract_batch.py run --partitions test --allow-test --workers 4 --min-free-gb 6.5 --max-minutes 8
python scripts/extract_batch.py verify --partitions train,val,test --allow-test
```

`run` thoát 3 khi còn việc: chạy lại đúng lệnh đó để làm tiếp. Thoát 75 là đã dừng vì RAM trống dưới ngưỡng quá 10 giây. Mỗi tiến trình tốn khoảng 1–1,2 GB. Trong đợt trích này RAM trống có lúc xuống 4,4 GB (đợt đầu, 5 tiến trình, ngưỡng 5,5) và 4,8 GB (3 tiến trình) khi các việc khác cùng chạy: ngưỡng chỉ ngừng nhận clip mới, không giữ chỗ RAM. Số đo tốc độ và RAM theo số tiến trình: [data-card.md](data-card.md) mục 5.

## Quyền thư mục

`scripts/private_dir.ps1` bỏ thừa kế và chỉ để lại tài khoản đang dùng, SYSTEM, Administrators. Áp cho thư mục cache, kho `D:/signora-derived/.dvc` và remote `D:/signora-dvc-remote`.

```powershell
powershell -ExecutionPolicy Bypass -File scripts/private_dir.ps1 -Action Check   # thoát 1 nếu sai
powershell -ExecutionPolicy Bypass -File scripts/private_dir.ps1 -Action Apply
```

`Apply` lưu ACL cũ vào `D:/signora-derived/acl-backup/` trước khi đổi. Hoàn lại: `icacls <thư mục cha> /restore <tệp .acl>`. Trước khi đổi, cả ba nơi thừa kế quyền sửa cho mọi tài khoản đã đăng nhập. Sau khi đổi, `Check` không còn mục nào sai, và đọc, ghi, `verify` vẫn chạy.

## DVC

Đã đẩy sang remote trên cùng máy `D:/signora-dvc-remote` (7.608 tệp, 4,52 GB), không có remote mạng. Con trỏ `manifests/dvc/keypoints.dvc` chỉ chứa hash, dung lượng, số tệp và tên thư mục.

Thử khôi phục từ remote ra thư mục mới: 7.608/7.608 tệp giống sha256 bản gốc, 7.604/7.604 tệp `.npz` khớp manifest. Bản thử đã xoá. Remote nằm cùng ổ D với bản gốc nên không chống được hỏng ổ đĩa. Lệnh: [manifests.md](manifests.md).
