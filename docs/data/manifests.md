# Manifest huấn luyện và đánh giá (SN-005)

Ba vocab, mỗi vocab ba tệp trong `manifests/`: `<vocab>.csv` (lớp đã biết), `<vocab>.unknown.csv` (pool âm), `<vocab>.json` (nhãn, quy tắc, số đếm, hash). `sources.json` giữ SHA-256 ba CSV gốc. Seed `20261224`. Sinh lại hoặc kiểm:

```powershell
python -m ml.data.manifests --data-root <...>/VieSign10K/VieSign10K [--check]
```

Trainer chỉ lấy dữ liệu qua `ml.data.guards.learning_data(load_manifest(vocab))`. Hàm này trả `train`, `val`, `unknown_val`, không bao giờ trả dòng test. Code tự ghép dòng để fit (scaler, pretrain, refit) phải gọi `guard_fit`. Chốt chặn tra lại signer, nhãn và hash theo `manifests/viesign/inventory.csv`, không tin cột trong manifest.

**Cổng SN-003 đã mở** (An duyệt 25/12/2026). `manifests/GATE_OPEN.json` gắn với hash của ba manifest; đổi manifest thì trainer từ chối cho tới khi An duyệt lại (`viesign-audit.md` mục 6).

## Số đếm (clip / lớp / signer)

| Role | evaluation-447 | evaluation-subset | app-demo |
|---|---|---|---|
| train | 2.344 / 447 / 25 | 859 / 94 / 20 | 847 / 104 / 18 |
| val | 1.020 / 447 / 13 | 318 / 94 / 9 | 88 / 39 / 11 |
| test | 887 / 447 / 12 | 253 / 94 / 6 | 270 / 101 / 6 |
| unknown_val | 896 / 473 / 11 | 896 / 473 / 11 | 80 / 35 / 7 |
| unknown_test | 439 / 205 / 9 | 439 / 205 / 9 | 426 / 199 / 9 |

## Quy tắc

- **Cột split:** `ISLR_447classes_4252videos.csv` dùng `split`; `ISLR_447_all_rows.csv` dùng `split_signer_independent`. Tên tệp lạ bị từ chối.
- **evaluation-447 / evaluation-subset:** giữ nguyên benchmark, kể cả cặp trùng byte trong cùng split, trừ một clip val (`VTV2172`) cùng lần quay với clip test `VTV2168`. Tập con là 94 lớp có train ≥ 6, val ≥ 2, test ≥ 2. `label_id` theo thứ tự `sorted()` của nhãn nguồn, giống README của VieSign.
- **Pool âm:** lấy từ 735 lớp ngoài SI447. Signer val vào `unknown_val`, signer test vào `unknown_test`; signer train và signer chưa gán bị loại. 72 lớp có ở cả hai phía chia 36/36 theo seed, dùng chung cho cả ba vocab. Danh sách nằm trong JSON. Ví dụ lịch sử 891/443 trong spec không còn danh sách lớp nên không tái lập; số trên là số của quy tắc cố định này.
- Pool của tập con giống pool của 447. 353 lớp SI447 ngoài tập con không được đưa vào, vì checkpoint khởi tạo từ 447 đã học chúng.
- **app-demo:** 94 lớp lõi giữ `label_id` của tập con (0–93), mười từ bổ sung là 94–103.
  - Train: SI447-train lõi và clip bổ sung của signer train/val.
  - App-dev (`role=val`): sáu signer SI447-train giữ riêng (15, 25, 29, 30, 55, 56; 48 clip) cộng SI447-val lõi của các signer không có clip trong app-train (40 clip).
  - Bốn signer val (6, 19, 20, 24) có clip bổ sung trong train, nên 277 clip lõi của họ và clip của họ trong pool âm bị bỏ khỏi app. Đây là lý do app-dev và `unknown_val` nhỏ.
  - Khử trùng: bỏ sáu bản trùng byte trong train.

## Giới hạn cần nêu khi báo cáo app

- App-dev phủ 39/94 lớp lõi và **không có từ bổ sung nào**: mọi clip bổ sung học được đều thuộc người đang ở train. Ngưỡng của app vì vậy là heuristic, không gọi là đã hiệu chuẩn.
- `bạn`, `muốn`, `ai` không có clip test: chỉ demo, không báo accuracy/F1.
- `nhà` học từ một người duy nhất (5 clip). `bạn` còn 2 clip train sau khi khử trùng.
- Nếu app khởi tạo từ checkpoint evaluation, checkpoint đó đã học sáu signer train của app-dev. Khi ấy chỉ app-dev có `partition=val` (40 clip) còn độc lập signer.

## Xung đột nhãn đã biết

- `B0912` (`trường_cấp_hai`) và `B0913` (`trường_cấp_ba`) giống hệt byte, đều ở SI447-val. Benchmark giữ nguyên theo quyết định 10/12/2026: một trong hai chắc chắn bị chấm sai ở mọi mô hình. App bỏ cả hai.
- `VTV0371` (`vở`, excluded) và `VTV0372` (`quyển_vở`, SI447-train): benchmark giữ `VTV0372`; `VTV0371` thuộc signer train nên không vào pool nào.
- `W00032B` / `W01294B` đều nằm ngoài SI447.

## Cache keypoint và DVC (D11)

`scripts/dvc_setup.ps1` tạo kho DVC ở `D:/signora-derived` (không gắn Git) với remote `D:/signora-dvc-remote`:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/dvc_setup.ps1 -Action Init     # một lần
powershell -ExecutionPolicy Bypass -File scripts/dvc_setup.ps1 -Action Push     # sau khi trích xong (SN-009)
powershell -ExecutionPolicy Bypass -File scripts/dvc_setup.ps1 -Action Restore  # kiểm khôi phục
```

`Push` chép con trỏ vào `manifests/dvc/keypoints.dvc`; chỉ con trỏ này được commit. Manifest nằm trong Git nên không track bằng DVC. `Init` và `Restore` tự đặt quyền riêng tư cho thư mục trước khi ghi dữ liệu. Ba lệnh đã chạy trên cache thật ngày 24/12/2026, bản khôi phục khớp sha256 toàn bộ ([keypoint-cache.md](keypoint-cache.md)). Trích lại hoặc đổi cache thì chạy lại `Push` và commit con trỏ mới.
