# Cổng cuối trên SHA phát hành (SN-038)

Chạy theo thứ tự trên laptop A, sau khi đã đóng băng tính năng. Cổng nào đỏ thì sửa, ra SHA mới, rồi chạy lại cổng đó và mọi cổng phụ thuộc nó. Không đánh dấu ĐẠT theo kết quả của SHA cũ.

**Trạng thái: chưa có SHA phát hành nên chưa cổng nào đạt.** Dấu ✔ là câu lệnh đã chạy thử được ngày 24/12/2026, bằng dữ liệu tổng hợp hoặc trên nhánh phát triển. Dấu ✎ là câu lệnh viết theo mã, chưa chạy. Cả hai đều **không** phải kết quả nghiệm thu.

| Người chạy | Ngày | `source_sha` | Phiên bản release |
|---|---|---|---|
| | | | |

## Chuẩn bị

Lệnh dưới đây dùng PowerShell ở gốc repo, trong môi trường có đủ nhóm `app`, `ml`, `api`, `dev`.

```powershell
$env:PYTHONPATH = 'src;.'; $env:PYTHONUTF8 = '1'
$V = 'v1.0.0'                                        # phiên bản release
$R = Get-Content -Raw releases\$V.json | ConvertFrom-Json
$SHA = $R.source_sha
```

Việc nặng (toàn bộ pytest, build exe, đo độ trễ) chạy lần lượt, không chạy cùng lúc với trích keypoint hay huấn luyện. Lưu đầu ra vào `plan/sn-038-evidence/`.

## 1. Mã nguồn

| # | Cổng | Lệnh | Đạt khi | Kết quả |
|---|---|---|---|---|
| 1.1 | Cây sạch, đúng SHA ✔ | `git status --porcelain`; `git diff --stat $SHA HEAD` | Lệnh đầu không in gì. Lệnh sau chỉ có `releases/$V.json` | |
| 1.2 | CI và Build exe xanh ở đúng SHA ✔ | `gh run list --commit $SHA --json workflowName,conclusion` | Có `CI` và `Build exe`, đều `success` | |
| 1.3 | Lint, định dạng, kiểu ✔ | `python -m ruff check .`; `python -m ruff format --check .`; `python -m mypy` | Cả ba mã thoát 0 | |
| 1.4 | Toàn bộ test ✔ | `python -m pytest -q -rs` | 0 failed. Đọc danh sách bỏ qua: chỉ được là test cần PostgreSQL hoặc kho thật (đã chạy ở 1.5) và 2 test symlink nếu Windows chưa bật Developer Mode (CI chạy trên Linux) | |
| 1.5 | Test với PostgreSQL + pgvector thật, gồm migration lên, lùi, lên ✔ | Khối lệnh dưới bảng | 0 failed, 0 skipped | |
| 1.6 | Parity offline và live ✔ | `python -m pytest -q -rs tests/parity` | 0 failed, 0 skipped | |
| 1.7 | Git không chứa dữ liệu, trọng số, secret ✔ | `git ls-files \| Select-String '\.(mp4\|webm\|avi\|mov\|mkv\|npz\|npy\|pt\|pth\|ckpt\|onnx\|safetensors\|joblib\|pkl\|task\|zip\|env\|pem\|key)$'` | Không in dòng nào | |

```powershell
# 1.5: container riêng, tự xoá khi dừng, không đụng dữ liệu của Compose
docker run --rm -d --name signora-gate-pg -e POSTGRES_PASSWORD=gate -p 127.0.0.1:5544:5432 pgvector/pgvector:0.8.7-pg17-bookworm
Start-Sleep 10
$env:SIGNORA_TEST_DATABASE_URL = 'postgresql://postgres:gate@127.0.0.1:5544/postgres'
python -m pytest -q -m postgres -rs
Remove-Item Env:SIGNORA_TEST_DATABASE_URL; docker stop signora-gate-pg
```

## 2. Dữ liệu và mô hình

| # | Cổng | Lệnh | Đạt khi | Kết quả |
|---|---|---|---|---|
| 2.1 | Manifest khớp dữ liệu ✎ | `python -m ml.data.manifests --data-root <...>/VieSign10K/VieSign10K --check` | Mã 0 | |
| 2.2 | Chuỗi đánh giá khớp ✔ | `python -m ml.sequences.manifest --check` | Mọi tệp `khớp`, mã 0 | |
| 2.3 | Bundle trong release là gói `app_demo` học từ dữ liệu thật ✎ | `$R.bundle \| Format-List` | `model_role` là `app_demo`; `training_manifest_hash` khác `synthetic` | |
| 2.4 | Bảng kết quả trong báo cáo đúng lần chấm đã khoá ✎ | So `D:/signora-derived/runs/test/tables.md` với `docs/report/bao-cao.md` | Khớp từng số. Số của app không nằm trong bảng so sánh | |

## 3. Release, deploy, lui bản

Cần hai release đã từng deploy trên máy này để thử lui bản. Mã thoát xem ở [cd-rollback.md](cd-rollback.md).

| # | Cổng | Lệnh | Đạt khi | Kết quả |
|---|---|---|---|---|
| 3.1 | Manifest hợp lệ ✔ | `python scripts/release_manifest.py validate releases/$V.json` | `OK $V <sha>` | |
| 3.2 | Deploy ✔ (gói tổng hợp) | `powershell -ExecutionPolicy Bypass -File scripts\deploy.ps1 -Manifest releases\$V.json` | Mã 0, có `[deploy_ok]` | |
| 3.3 | API sẵn sàng ✔ | `curl.exe -s http://127.0.0.1:8000/readyz` | `"status":"ready"` với `bundle`, `database`, `lookup` | |
| 3.4 | API đúng mô hình ✔ | `curl.exe -s http://127.0.0.1:8000/v1/version` | `bundle_version`, `model_role`, `extractor_version` khớp `$R.bundle` | |
| 3.5 | Image dựng từ đúng SHA ✔ | `docker image inspect --format '{{index .Config.Labels \"org.opencontainers.image.revision\"}}' (docker inspect --format '{{.Image}}' signora-api-1)` | Bằng `$SHA` | |
| 3.6 | Lui bản ✔ (gói tổng hợp) | `powershell -ExecutionPolicy Bypass -File scripts\rollback.ps1` | Mã 0, `/v1/version` trả bản trước | |
| 3.7 | Đưa bản phát hành trở lại ✔ (gói tổng hợp) | Lặp 3.2, 3.3, 3.4 | Như trên | |
| 3.8 | Compose đủ dịch vụ ✔ | `docker ps --filter name=signora- --format '{{.Names}} {{.Status}}'` | `api`, `postgres`, `mlflow`, `prometheus`, `grafana` đều chạy | |

## 4. App

| # | Cổng | Lệnh hoặc việc | Đạt khi | Kết quả |
|---|---|---|---|---|
| 4.1 | Client trong release đúng tệp ✔ | `(Get-FileHash D:\signora-releases\releases\$V\$($R.client.archive)).Hash` | Bằng `$R.client.sha256` | |
| 4.2 | App đã giải nén tự kiểm, nối API thật ✔ (API giả) | Mục 2.5 và 2.6 của [kiem-may-sach.md](kiem-may-sach.md) | `0 sai`; mã 0; `source_sha` bằng `$SHA` | |
| 4.3 | Máy sạch | Toàn bộ [kiem-may-sach.md](kiem-may-sach.md) với đúng client này | Không có lỗi chặn phát hành | |
| 4.4 | Độ trễ ✎ | Mục "Đo chính thức" của [do-tre.md](do-tre.md) | Đủ 100 lượt mỗi đường, tệp kết quả ghi `official` | |

## 5. Tra cứu và ảnh minh hoạ

| # | Cổng | Lệnh | Đạt khi | Kết quả |
|---|---|---|---|---|
| 5.1 | Mọi mục danh mục có clip trên máy ✔ | `curl.exe -s http://127.0.0.1:8000/v1/lookup/status` | `playable_entries` bằng `entries`; `semantic.available` là `true` | |
| 5.2 | Link clip là link local và mở được ✔ | Khối lệnh dưới bảng | Mọi dòng bắt đầu bằng `/v1/media/`, mã 200 | |
| 5.3 | Ảnh đang phục vụ đúng release ✎ | So `illustrations.snapshot_version` ở 5.1 với `$R.illustrations` | Khớp. Release không ghim ảnh thì ghi rõ "không kèm ảnh" | |
| 5.4 | Mọi bước đã duyệt, đúng hash ✔ (chưa có ảnh) | `python -m scripts.illustration_review --report` | `snapshot_sha256` bằng `$R.illustrations.snapshot_sha256`. Chép `words_with_images` và `words_without_images` vào báo cáo | |
| 5.5 | Không lộ khung người thật ✔ (ảnh tổng hợp) | Khối lệnh dưới bảng | `trùng tham chiếu: 0`, mã 0 | |

```powershell
# 5.2: chỉ hỏi tiêu đề, không tải clip
$body = [Text.Encoding]::UTF8.GetBytes('{"text": "mẹ đau bụng đi bệnh viện"}')
$found = Invoke-RestMethod http://127.0.0.1:8000/v1/lookup -Method Post -ContentType application/json -Body $body
foreach ($url in $found.matches.variants.video_url) {
  "$url $((Invoke-WebRequest "http://127.0.0.1:8000$url" -Method Head -UseBasicParsing).StatusCode)"
}

# 5.5: so hash từng tệp trong kho ảnh API đọc với khung gốc và hình que ở staging
python -c "import hashlib,pathlib,sys; h=lambda r:{hashlib.sha256(f.read_bytes()).hexdigest() for f in pathlib.Path(r).rglob('*') if f.is_file()}; served=h(sys.argv[1]); both=served&h(sys.argv[2]); print(len(served),'tệp phục vụ, trùng tham chiếu:',len(both)); sys.exit(bool(both) or not served)" D:/signora-releases/illustrations D:/signora-derived/illustration-refs
```

5.4 cần `SIGNORA_DATABASE_URL` trỏ tới PostgreSQL chứa hồ sơ duyệt. Snapshot chỉ tạo được từ bộ đã duyệt trọn, nên hash khớp nghĩa là mọi bước đã duyệt. 5.5 chỉ bắt được tệp trùng từng byte; người duyệt vẫn phải xem bằng mắt.

## 6. Hai luồng demo

Người chạy và người kiểm chứng là hai người khác nhau. Trình tự và lời nói ở mục 2 của [slide.md](../report/slide.md).

| # | Luồng | Đạt khi | Kết quả |
|---|---|---|---|
| 6.1 | Ký hiệu → chữ: **Một từ** rồi **Chuỗi ký hiệu**, camera thật, app giải nén từ client của release | Đi hết trình tự, không phải mở lại app. Ghi mọi lượt, kể cả lượt sai | |
| 6.2 | Chữ → ký hiệu: hai câu tra cứu trong kịch bản | Đúng số thẻ và phần tô đỏ như mục 6 của [kiem-may-sach.md](kiem-may-sach.md) | |
| 6.3 | Grafana | Có số liệu của chính phiên vừa chạy | |

## 7. Diễn tập sự cố

Làm sau khi mục 1–6 đạt, trên đúng máy và app sẽ mang đi demo. Mỗi ca bấm giờ từ lúc gây sự cố tới lúc demo tiếp được. Quá 30 giây thì khi demo thật chuyển sang phương án dự phòng.

`DC` là `docker compose -p signora --env-file D:/signora-releases/compose.env --env-file D:/signora-releases/releases/$V/release.env -f infra/compose.yaml`. ✎

| # | Gây sự cố | Mong đợi | Khôi phục | Kết quả, số giây |
|---|---|---|---|---|
| 7.1 | Tắt Wi-Fi và rút dây mạng rồi chạy lại 6.1, 6.2 | Không ảnh hưởng, mọi thứ chạy trên máy | Bật lại | |
| 7.2 | `DC stop api` khi đang ghi ở **Một từ**, bấm F5 | "Không kết nối được API…", có nút **Gửi lại lượt vừa rồi** | `DC start api`, chờ **API sẵn sàng**, bấm gửi lại | |
| 7.3 | `DC stop api` khi **Chuỗi ký hiệu** đã có thẻ | "Mất kết nối với API", thẻ còn nguyên | `DC start api`, F5, ra dấu tiếp | |
| 7.4 | `DC pause api`, gửi một lượt | Khoảng 20 giây sau: "API không phản hồi kịp" | `DC unpause api`, gửi lại | |
| 7.5 | `DC stop postgres`, rồi nhận diện và tra `mẹ` | Cả hai vẫn chạy vì danh mục đã nạp vào bộ nhớ; mất gợi ý theo nghĩa; `/readyz` trả 503 | `DC start postgres` | |
| 7.6 | Khởi động lại Docker Desktop | App báo **Chưa có API**. Dịch vụ **không** tự bật lại | `DC start`, chờ `/readyz` | |
| 7.7 | Chặn quyền camera như mục 4 của [kiem-may-sach.md](kiem-may-sach.md) | "Windows đang chặn camera" | Bấm **Mở cài đặt camera**; không kịp thì **Chọn video…** | |
| 7.8 | Rút camera khi đang ghi | Lượt bị huỷ, có câu giải thích | Cắm lại, **Bật camera** | |
| 7.9 | Deploy một release sai digest image (khối lệnh dưới bảng) | "TỪ CHỐI", mã 2, app vẫn dùng được trong lúc đó | Không cần | |
| 7.10 | Mở hai cửa sổ, chạy `deploy.ps1` gần như cùng lúc | Lượt sau mã 3, không đụng dịch vụ | Chờ lượt đầu xong | |
| 7.11 | Coi như bản mới có lỗi: `scripts\rollback.ps1` | Mã 0, app nối lại với bản trước | Deploy lại `$V` | |
| 7.12 | Kết thúc `Signora.exe` bằng Task Manager | Mở lại được ngay, không kẹt camera | Mở lại app | |
| 7.13 | Mở app của bản khác, hoặc API giả ở mục 9 của [kiem-may-sach.md](kiem-may-sach.md) | **API không tương thích**, F5 bị khoá | Mở đúng app của `$V` | |
| 7.14 | Mở video dự phòng khi mọi cách trên đều hỏng | Phát được, đã nói rõ ngày quay và phiên bản | | |

```powershell
# 7.9: phiên bản giả và digest toàn số 0. Docker sẽ thử tải image này rồi báo không có.
$bad = (Get-Content -Raw releases\$V.json) -replace 'sha256:[0-9a-f]{64}', ('sha256:' + '0' * 64) -replace [regex]::Escape("`"$V`""), '"v0.0.0-thu"'
[IO.File]::WriteAllText("$env:TEMP\release-hong.json", $bad)
powershell -ExecutionPolicy Bypass -File scripts\deploy.ps1 -Manifest $env:TEMP\release-hong.json; "mã $LASTEXITCODE"
```

`deploy.ps1` kiểm client rồi image, đều trước khi đụng dịch vụ. Tệp `.zip` của bản đang chạy còn trong `D:\signora-releases\inbox` thì ca này dừng ở image; không còn thì dừng sớm hơn với câu "Không thấy client". Cả hai đều là mã 2.

## 8. Video dự phòng và chốt

- [ ] Quay 3–5 phút bằng bản đã qua mục 1–6. Người trong hình là thành viên nhóm và đã đồng ý. Không quay clip VieSign ở cỡ lớn nếu video sẽ được gửi ra ngoài máy, vì quyền từng clip chưa xác minh.
- [ ] Ghi vào đầu video: ngày quay, phiên bản, `source_sha`. Lưu ngoài Git, để sẵn một bản ở máy thứ hai.
- [ ] Mọi mục chưa đạt có trong `docs/report/huong-phat-trien.md` và trên thẻ, kèm trạng thái thật.
- [ ] Hai người cùng ký dưới đây rồi mới coi là SHA phát hành.

| | An | Dương |
|---|---|---|
| Cổng đã tự chạy hoặc kiểm chứng | | |
| Ngày, giờ | | |
