# Kiểm app trên máy Windows sạch (SN-030)

Dành cho người kiểm, không cần biết lập trình. Làm lần lượt từ trên xuống, mất khoảng 60–90 phút. Mỗi bước có kết quả mong đợi. Thấy khác thì ghi **LỖI** kèm câu app hiện ra, rồi đi tiếp.

**Trạng thái: chưa ai chạy trên máy sạch.** Lệnh có dấu ✔ đã chạy đúng trên máy phát triển ngày 24/12/2026. Lệnh có dấu ✎ mới viết theo mã, chưa chạy.

## Quy tắc

- Chép tệp này ra `plan/sn-030-evidence/kiem-may-sach-<ngày>.md` rồi điền vào bản chép.
- Cột **Kết quả** ghi `ĐẠT`, `LỖI` hoặc `KHÔNG KIỂM` kèm lý do. Không bỏ trống.
- Chỉ chụp màn hình khi trong hình không có người. Không gửi video hay ảnh người qua chat.
- Máy ảo không dùng được webcam thì ghi `KHÔNG KIỂM` ở phần 3, rồi làm phần đó trên một máy Windows khác.
- Tài khoản Windows mới trên máy phát triển **không** tính là máy sạch.

## 1. Chuẩn bị

### 1.1. Người phụ trách bản phát hành đưa

| Thứ cần | Giá trị |
|---|---|
| Client `.zip` của bản phát hành và SHA-256 của nó (mục `client` trong `releases/<phiên bản>.json`) | |
| Phiên bản, `source_sha` | |
| Tên gói mô hình (`bundle_version`) app phải hiện | |

### 1.2. Nối tới API

App chỉ gọi `http://127.0.0.1:8000`, và API chỉ mở trên chính máy chạy Docker. Chọn một cách:

- **Cách A, máy kiểm có Docker Desktop:** deploy đúng bản phát hành trên máy kiểm theo `docs/ops/cd-rollback.md`. Cần chép clip tra cứu sang máy này, nên hỏi An trước.
- **Cách B, API ở laptop A:** mở đường hầm SSH từ máy kiểm và giữ nguyên cửa sổ đó. Laptop A phải bật OpenSSH Server, tức là mở một cổng ra mạng nội bộ: **chỉ An được bật**, và tắt ngay sau buổi kiểm.

  ```powershell
  ssh -N -L 8000:127.0.0.1:8000 <tài khoản>@<địa chỉ laptop A>      # ✎
  ```

Kiểm: mở `http://127.0.0.1:8000/readyz` trong trình duyệt của máy kiểm, phải thấy `"status":"ready"`.

### 1.3. Hai video để thử

Tự quay bằng Windows Camera, một mình trong hình, lưu vào `D:\Kiểm thử Signora\` (không có ổ D thì dùng `C:\Kiểm thử Signora\`):

- `mẹ uống nước.mp4`: 3–5 giây, một động tác.
- `quá dài.mp4`: trên 40 giây.

Tạo thêm tệp hỏng: ✔

```powershell
Set-Content 'D:\Kiểm thử Signora\tệp hỏng.mp4' 'khong phai video'
```

Xoá cả ba tệp sau khi kiểm xong.

## 2. Máy và bản cài

Mở PowerShell thường, không cần quyền quản trị.

**2.1. Cấu hình máy** ✔

```powershell
Get-CimInstance Win32_OperatingSystem | Format-List Caption, Version, OSArchitecture, TotalVisibleMemorySize
Get-CimInstance Win32_Processor | Format-List Name
Get-PnpDevice -Class Camera, Image -Status OK -ErrorAction SilentlyContinue | Format-List FriendlyName
```

**2.2. Máy không có Python và công cụ lập trình** ✔ Lệnh không được in ra dòng nào.

```powershell
Get-Command python, py, uv, conda, git, node, cl, gcc, cmake -ErrorAction SilentlyContinue |
  Where-Object Source -notlike '*\WindowsApps\*' | Format-List Name, Source
Get-ChildItem HKLM:\SOFTWARE\Python, HKCU:\SOFTWARE\Python -ErrorAction SilentlyContinue
```

`WindowsApps\python.exe` là lối tắt tới Microsoft Store có sẵn trên Windows, không phải Python.

**2.3. Tệp tải về đúng bản** ✔ So với SHA-256 ở mục 1.1.

```powershell
(Get-FileHash '<đường dẫn client .zip>').Hash
```

**2.4. Giải nén** vào `D:\Kiểm thử Signora\`, để có `D:\Kiểm thử Signora\Signora\Signora.exe`. Đường dẫn cố ý có dấu và khoảng trắng.

**2.5. Đủ và đúng mọi tệp** ✔ Dòng cuối phải là `0 sai`.

```powershell
$App = 'D:\Kiểm thử Signora\Signora'; $bad = 0; $n = 0
foreach ($line in [IO.File]::ReadAllLines("$App\SHA256SUMS")) {
  $hash, $name = $line -split '  ', 2; $n++
  if ((Get-FileHash -LiteralPath "$App\$name").Hash -ne $hash) { $bad++; "SAI $name" }
}
"$n tệp, $bad sai"
```

**2.6. App tự kiểm** ✔ Mất dưới một phút, cửa sổ có thể nháy lên rồi tắt. Mã thoát phải là 0, mọi dòng phải là `True`, `source_sha` phải khớp mục 1.1 và không có đuôi.

```powershell
Set-Location 'D:\Kiểm thử Signora'
$p = Start-Process .\Signora\Signora.exe -ArgumentList '--smoke', 'bao-cao-smoke.json', '--api', 'http://127.0.0.1:8000' -Wait -PassThru
"mã $($p.ExitCode)"
$r = Get-Content -Raw -Encoding UTF8 bao-cao-smoke.json | ConvertFrom-Json
$r.checks | Format-Table ok, name, detail -Wrap; $r.build | Format-List
```

| Bước | Mong đợi | Kết quả | Ghi chú |
|---|---|---|---|
| 2.1 | Windows 10/11 64-bit. Chép cấu hình vào ghi chú | | |
| 2.2 | Không in dòng nào | | |
| 2.3 | Khớp SHA-256 | | |
| 2.5 | `0 sai` | | |
| 2.6 | Mã 0, tất cả `True` kể cả dòng `api`, đúng `source_sha` | | |
| 2.7 | Bấm đúp `Signora.exe`: cửa sổ mở. Windows có thể hiện "Windows protected your PC" vì app chưa ký số: bấm **More info**, **Run anyway**, và ghi lại là có gặp | | |
| 2.8 | Góc phải ghi **API sẵn sàng**, tên gói mô hình khớp mục 1.1 | | |

## 3. Camera thật

| Bước | Thao tác | Mong đợi | Kết quả | Ghi chú |
|---|---|---|---|---|
| 3.1 | Tab **Một từ**, bấm **Bật camera** | Thấy hình trong khoảng 10 giây, hình lật gương, điểm mốc bám theo hai tay và vai | | Số giây: |
| 3.2 | Đưa tay phải lên | Tay ở bên phải màn hình cũng đưa lên. Bỏ chọn **Lật gương hình xem trước**: tay đổi bên, điểm mốc vẫn bám đúng tay | | |
| 3.3 | F5, chờ đếm ngược 3 giây, ra dấu một từ, F5 | Hiện từ kèm "Ba từ gần nhất", hoặc "Mô hình chưa chắc" | | Từ ra dấu, từ app đưa: |
| 3.4 | Bấm **Xác nhận từ này** | Từ vào mục "Từ đã xác nhận" | | |
| 3.5 | F5, hạ tay ngoài khung hình, F5 | "Không nhận được: … Hãy làm lại.", không đoán ra từ | | |
| 3.6 | Tab **Chuỗi ký hiệu**: F5, ra dấu hai từ, nghỉ tay khoảng một giây sau mỗi từ, F5 | Thẻ hiện ngay sau mỗi lần nghỉ, không đợi F5. Đủ hai thẻ, đúng thứ tự | | Số thẻ: |
| 3.7 | Đang ghi thì rút camera USB, hoặc tắt camera bằng phím/nắp che của máy | Rút USB: "Camera dừng giữa lượt nên lượt này bị huỷ". Nắp che chỉ làm hình đen, app không báo lỗi | | Cách đã làm: |
| 3.8 | Cắm lại, bấm **Bật camera** | Có hình lại, không phải mở lại app | | |
| 3.9 | Sang tab **Tra cứu** | Đèn camera tắt. Quay lại tab cũ thì camera tự bật | | |

Mô hình nhận sai từ thì ghi lại, không tính là lỗi app. Lỗi app là treo, đóng đột ngột, thiếu thẻ, hoặc hiện kết quả của lượt đã huỷ.

## 4. Quyền camera

| Bước | Thao tác | Mong đợi | Kết quả | Ghi chú |
|---|---|---|---|---|
| 4.1 | Tắt camera trong app. Mở **Cài đặt > Quyền riêng tư và bảo mật > Camera**, tắt **Cho phép ứng dụng trên máy tính truy cập camera**. Bấm **Bật camera** | "Windows đang chặn camera." kèm đường dẫn tới cài đặt. App không treo | | |
| 4.2 | Bấm **Mở cài đặt camera** | Mở đúng trang Camera của Windows | | |
| 4.3 | Bật lại quyền, bấm **Bật camera** | Có hình, không phải mở lại app | | |
| 4.4 | Lặp lại 4.1 với công tắc **Truy cập camera** ở đầu trang (cần quyền quản trị) | Như 4.1 | | |
| 4.5 | Khi camera bị chặn, sang tab **Tra cứu** | Vẫn tra được | | |

Bật lại cả hai công tắc trước khi đi tiếp.

## 5. Tệp video có dấu

Ở tab **Một từ**, bấm **Chọn video…**.

| Bước | Thao tác | Mong đợi | Kết quả | Ghi chú |
|---|---|---|---|---|
| 5.1 | Chọn `mẹ uống nước.mp4` | "Đang trích keypoint từ mẹ uống nước.mp4", thanh tiến độ chạy, rồi có kết quả | | Số giây: |
| 5.2 | Chọn `quá dài.mp4` | "Video dài hơn 900 khung hình (khoảng 30 giây)…", app không tự cắt | | |
| 5.3 | Chọn `tệp hỏng.mp4` | "Không đọc được video: …" | | |
| 5.4 | Sau 5.3, chọn lại `mẹ uống nước.mp4` | Chạy bình thường | | |

## 6. Tra cứu và phát clip

Hai câu dưới đã chạy trên danh mục 7.664 clip ngày 24/12/2026.

| Bước | Thao tác | Mong đợi | Kết quả | Ghi chú |
|---|---|---|---|---|
| 6.1 | Tra `mẹ đau bụng đi bệnh viện` | Bốn thẻ: mẹ, đau bụng, đi, bệnh viện. Không có phần tô đỏ | | |
| 6.2 | Bấm từng thẻ | Clip tự phát, có dòng **Nguồn** và **Quyền sử dụng** | | |
| 6.3 | Bấm **Chậm một nửa**, **Tạm dừng**, **Phát**; đổi **Biến thể** | Đúng tác dụng, đổi biến thể thì đổi clip | | |
| 6.4 | Tra `tôi muốn uống nước` | "tôi" tô đỏ, chỉ là gợi ý phải bấm mới dùng. Ba từ còn lại có thẻ | | |
| 6.5 | Tra `mẹ 😀 xyzabc` | "mẹ" có thẻ; biểu tượng và "xyzabc" tô đỏ đúng chỗ | | |
| 6.6 | Nếu có nút **Minh hoạ từng bước** thì bấm, xem hết các bước | Đúng thứ tự, có ghi chú "Ảnh minh hoạ do AI sinh…". Bản phát hành không kèm ảnh thì không có nút: ghi `KHÔNG KIỂM` | | |

## 7. Huỷ

| Bước | Thao tác | Mong đợi | Kết quả | Ghi chú |
|---|---|---|---|---|
| 7.1 | Tab **Một từ**: F5, bấm Esc khi đang đếm ngược | Về màn hình đầu | | |
| 7.2 | F5, ra dấu, bấm Esc khi đang ghi. Chờ 10 giây | Không có kết quả nào hiện ra sau đó | | |
| 7.3 | Chọn `mẹ uống nước.mp4`, bấm Esc khi thanh tiến độ đang chạy. Chờ 10 giây | Như 7.2, nút **Chọn video…** bấm lại được | | |
| 7.4 | Tab **Chuỗi ký hiệu**: có ít nhất một thẻ, đang ghi thì bấm Esc | "Đã huỷ phiên. Từ đang ra dấu dở bị bỏ, các thẻ đã có vẫn giữ." | | |

## 8. Mất mạng, API chậm

Người giữ laptop A (hoặc máy có Docker) chạy lệnh trong cột Thao tác từ gốc repo. Viết tắt `DC` là `docker compose --env-file infra/.env -f infra/compose.yaml`; bản deploy bằng `deploy.ps1` thì dùng tên container: `docker stop signora-api-1`, `docker start signora-api-1`, `docker pause signora-api-1`, `docker unpause signora-api-1`. ✎

App chỉ biết mất API khi gọi tới, nên góc phải có thể vẫn ghi "API sẵn sàng" cho tới lần bấm kế tiếp.

| Bước | Thao tác | Mong đợi | Kết quả | Ghi chú |
|---|---|---|---|---|
| 8.1 | F5, ra dấu. `DC stop api` (cách B có thể đóng cửa sổ `ssh`). Bấm F5 để gửi | "Không kết nối được API…", có nút **Gửi lại lượt vừa rồi**. Góc phải đổi thành **Chưa có API** | | |
| 8.2 | `DC start api` (hoặc mở lại `ssh`), không bấm gì trong app | App tự về **API sẵn sàng**, chậm nhất khoảng 5 giây sau khi API sẵn sàng | | Số giây: |
| 8.3 | Bấm **Gửi lại lượt vừa rồi** | Có kết quả, không phải ra dấu lại | | |
| 8.4 | Tab **Chuỗi ký hiệu**: đang ghi và có một thẻ thì dừng API | "Mất kết nối với API. Các thẻ đã có vẫn được giữ…" Thẻ còn nguyên | | |
| 8.5 | Bật lại API, F5, ra dấu tiếp | Thẻ mới nối sau thẻ cũ | | |
| 8.6 | Khi API đang dừng, bấm **Tra cứu** | Báo lỗi hoặc nút bị khoá kèm lý do, không treo | | |
| 8.7 | `DC pause api`, rồi gửi một lượt ở tab **Một từ** | Vẫn bấm được trong app. Sau khoảng 20 giây: "API không phản hồi kịp. Hãy thử lại." | | Số giây: |
| 8.8 | `DC unpause api`, chờ **API sẵn sàng**, bấm **Gửi lại lượt vừa rồi** | Có đúng một kết quả | | |
| 8.9 | Chỉ cách A: tắt Wi-Fi, rút dây mạng, làm lại 3.3 và 6.1 | Chạy như thường, app không cần Internet | | |

## 9. App và API lệch phiên bản

Trên máy có mã nguồn và môi trường `app` hoặc `dev`, mở một API giả khai báo sai phiên bản. Lệnh này không đụng API thật: ✔

```powershell
$env:PYTHONPATH = 'src;.'
python -c "import uvicorn; from tests.desktop.fake_api import Script, create_fake_app, version_info; uvicorn.run(create_fake_app(Script(version=version_info(extractor_version='khac-2'))), host='127.0.0.1', port=8010)"
```

Cách B thì mở thêm đường hầm `-L 8010:127.0.0.1:8010`. Trên máy kiểm, đóng app rồi chạy:

```powershell
& 'D:\Kiểm thử Signora\Signora\Signora.exe' --api http://127.0.0.1:8010
```

Cùng cặp app và API giả này, `Signora.exe --smoke` trên máy phát triển đã từ chối với lý do `extractor_version=… không được hỗ trợ`.

| Bước | Thao tác | Mong đợi | Kết quả | Ghi chú |
|---|---|---|---|---|
| 9.1 | Mở app như trên | Góc phải ghi **API không tương thích**, có dòng nêu lý do | | |
| 9.2 | Bật camera, bấm F5 | Nút Bắt đầu bị khoá, không gửi gì | | |
| 9.3 | Đóng app, tắt API giả, mở app bình thường | **API sẵn sàng** | | |

## 10. Đóng app

| Bước | Thao tác | Mong đợi | Kết quả | Ghi chú |
|---|---|---|---|---|
| 10.1 | Đang ghi ở tab **Chuỗi ký hiệu** thì đóng cửa sổ | Cửa sổ đóng ngay, đèn camera tắt | | |
| 10.2 | `Get-Process Signora -ErrorAction SilentlyContinue` | Không in dòng nào | | |
| 10.3 | Mở `%LOCALAPPDATA%\Signora\loi.log` nếu có | Trống hoặc không có vết lỗi mới. Có thì chép vết lỗi vào ghi chú; tệp này không chứa nội dung phiên | | |
| 10.4 | Tìm trong thư mục app và `%LOCALAPPDATA%\Signora` | Không có ảnh, video hay điểm mốc nào được lưu | | |

## 11. Kết luận

| | |
|---|---|
| Người kiểm, ngày giờ | |
| Máy, phiên bản Windows, RAM, camera | |
| Phiên bản, `source_sha`, SHA-256 của `.zip` | |
| Cách nối API (A hoặc B) | |
| Số bước ĐẠT / LỖI / KHÔNG KIỂM | |
| Lỗi chặn phát hành | |

Lỗi treo, đóng đột ngột, sai phiên bản mà vẫn chạy, hoặc hiện kết quả của lượt đã huỷ là lỗi chặn phát hành. Sửa mã xong phải build lại và làm lại phần liên quan với bản mới.
