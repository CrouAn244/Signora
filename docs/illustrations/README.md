# Ảnh minh hoạ từng bước (SN-031, SN-032, SN-033)

Đường đi của một từ: chọn khung từ clip VieSign → An duyệt khung → gửi sinh ảnh → An duyệt ảnh →
phát hành → API phục vụ. Chỉ khung An đã duyệt mới được gửi, chỉ bộ ảnh An đã duyệt trọn mới được
phục vụ.

## Trạng thái

| Phần | Trạng thái |
|---|---|
| Chọn khung, hình que, hàng đợi, hai cửa sổ duyệt | Chạy được, kiểm bằng dữ liệu tổng hợp |
| Bộ khung thật ở staging | Xuất dần theo cache keypoint, **chờ An duyệt**; xem `illustration_refs status` |
| Chất lượng mốc trên clip thật | NOT VERIFIED, chưa ai xem |
| Gửi ảnh thật tới Antigravity | **BỊ CHẶN**: chưa có căn cứ điều khoản và cài đặt tài khoản |
| Antigravity nhận hai ảnh, xuất tệp, quota, CLI không giao diện | NOT VERIFIED, chưa thử lần nào |
| Tỉ lệ ảnh sinh đạt | NOT VERIFIED |

Nguồn khung: VieSign-10K (Zenodo record 23610105), video gốc từ YouTube và QIPEDC. Quyền từng clip
chưa xác minh, chỉ dùng cho demo học tập ở máy local.

## Chuẩn bị

Mở Git Bash ở gốc repo, dùng Python có PySide6 và OpenCV (nhóm `app`):

```
export PYTHONPATH="src;." PYTHONUTF8=1
```

## Bước 1. Xuất khung

```
python -m scripts.illustration_refs build
python -m scripts.illustration_refs status
```

- Mỗi từ lấy một clip của signer SI447-train/val, chấm theo thời gian thấy rõ tay, thấy mặt và cỡ
  tay, rồi chọn 3-5 mốc lúc tay dừng hoặc đổi hướng.
- Từ còn clip chưa có keypoint thì được để lại. Chạy lại `build` sau khi trích xong, từ đã có bộ
  không bị chọn lại.
- Bị loại hẳn: signer SI447-test, signer chưa gán, clip decode lỗi, và clip mang cờ
  `test_signer_link` hoặc trùng byte với clip của signer bị chặn. Vì quy tắc cuối, **"muốn" và "ai"
  không còn clip nào** và chỉ tra cứu bằng video.

Kết quả ở `D:/signora-derived/illustration-refs/`. Đây là hình người thật: không chép vào repo, không
gửi qua chat hay dịch vụ khác.

## Bước 2. Duyệt khung

```
python -m scripts.illustration_frames
```

1. Chọn từ bên trái. Hàng trên là khung gốc, hàng dưới là hình que.
2. Bấm **Phát 0,5x** xem cả clip, so với các mốc. Bấm đúp vào ảnh để xem lớn.
3. Mốc chưa đúng: tua tới hình muốn lấy, bấm **Đổi mốc đang chọn sang hình đang hiện** (hoặc thêm,
   bỏ mốc), rồi **Xuất lại với các mốc này**. Clip không hợp thì chọn clip khác, **Dùng clip này**.
4. Kiểm theo danh sách nhắc bên phải, ghi tên, bấm **Duyệt bộ** hoặc **Không đạt**.

Bộ có dấu ⚠ cần xem kỹ: clip gần như tĩnh hoặc có nhiều lúc mất dấu tay. Đổi mốc hay đổi clip tạo
bản mới và bản cũ hết hiệu lực, kể cả khi đã duyệt.

## Bước 3. Ghi căn cứ gửi ảnh

Quyền phát video trong demo local **không** phải là quyền gửi khung hình cho Google. An tự đọc và
quyết định; chưa rõ thì để `not_allowed`, app vẫn tra cứu bằng video.

```
python -m scripts.illustration_jobs init
```

Mở `D:/signora-derived/illustration-work/legal-basis.json`, điền cho từng lô:

| Trường | Cần kiểm |
|---|---|
| `source_terms` | Giấy phép VieSign-10K trên Zenodo, điều khoản YouTube và QIPEDC: có cho dùng khung hình, tạo ảnh dẫn xuất không |
| `third_party_transfer` | Có được chuyển hình có mặt người cho bên thứ ba không, dựa vào đâu |
| `account_settings` | Trong đúng tài khoản Antigravity sẽ dùng: nội dung có bị dùng để huấn luyện không, đã tắt chưa, hội thoại lưu bao lâu, xoá thế nào |
| `checked_on`, `checked_by` | Ngày kiểm và người kiểm |
| `conclusion` | `allowed` hoặc `not_allowed` |
| `max_entries` | Lô đầu giữ 5 |

Không ghi mật khẩu hay token. Ghi kết luận tương ứng vào mục 10 của `docs/data/viesign-audit.md`.
Đổi thành `not_allowed` là lệnh `take` dừng ngay.

## Bước 4. Sinh ảnh

### Thử trước bằng ảnh tổng hợp

Để biết Antigravity có nhận cả hai ảnh và xuất được tệp không. Không cần căn cứ ở bước 3 vì không có
người thật trong ảnh:

```
python -m scripts.illustration_synthetic make
```

1. Lệnh tạo `D:/signora-derived/illustration-synthetic/step-01` và `step-02`, mỗi thư mục có
   `frame.png` (người vẽ phẳng), `stick.png` và `prompt.txt` như lô thật. Lệnh không gửi gì đi.
2. Mở phiên Antigravity mới, đính kèm hai ảnh của `step-01`, dán `prompt.txt`, lưu ảnh kết quả ra tệp.
3. Kiểm tệp: `python -m scripts.illustration_synthetic check 1 đường/dẫn/ảnh.png`.
4. Tự nhìn ảnh. Bước 1: tay phải giơ hai ngón cạnh đầu, tay trái xoè trước bụng. Bước 2: tay phải chỉ
   một ngón trước ngực, tay trái xoè giơ cao. Tay phải của nhân vật nằm bên **trái** ảnh.
5. Ghi vào bảng Trạng thái ở đầu trang: nhận đủ hai ảnh không, xuất được tệp không, còn bao nhiêu quota.

### Lô thật

```
python -m scripts.illustration_jobs enqueue --batch pilot-1 --words "mẹ,cơm"
python -m scripts.illustration_jobs take --count 1
```

1. `take` tạo `outbox/job-NNNNN/` gồm đúng `frame.png`, `stick.png`, `prompt.txt` và ghi là đã gửi.
2. Mở một phiên Antigravity **mới**, riêng cho sinh ảnh, chỉ cho đọc thư mục job đó. Không mở repo
   hay thư mục dữ liệu trong phiên này.
3. Đính kèm hai ảnh, dán nội dung `prompt.txt`, lưu ảnh kết quả ra tệp.
4. Nhận về: `python -m scripts.illustration_jobs receive SỐ_JOB đường/dẫn/ảnh.png --model "tên model"`
5. Không ra ảnh, bị từ chối hoặc hết hạn mức:
   `python -m scripts.illustration_jobs fail SỐ_JOB quota`, rồi `enqueue` lại để có lần thử mới.

`status` cho số job và job đang chờ kết quả. Job đã gửi không bao giờ tự gửi lại, kể cả khi máy tắt
giữa chừng. Nhận xong thì hai ảnh trong outbox bị xoá. Ảnh kết quả phải là PNG/JPEG/WebP, cạnh ngắn
từ 512 pixel, dưới 10 MB, và không được là chính ảnh đã gửi.

Đổi bộ khung hoặc đổi mẫu prompt sau khi xếp hàng thì `take` từ chối; chạy `cancel-queued` rồi
`enqueue` lại.

## Bước 5. Duyệt ảnh AI và phát hành

Cần PostgreSQL đang chạy, đã `python -m services.api.migrate up`, và biến `SIGNORA_DATABASE_URL`.

```
python -m scripts.illustration_review
python -m scripts.illustration_review --report
```

1. Chọn bộ, so ảnh AI với hình que, khung gốc và clip 0,5x.
2. Đánh dấu đủ tám mục, viết mô tả, bấm **Đạt**. Thiếu mục nào thì nút Đạt không bật. **Sinh lại**
   xếp ngay một lần thử mới; lần cũ và mô tả vẫn xem lại được ở ô "Lần sinh".
3. Còn nhận ra người thật thì loại, kể cả khi động tác đúng.
4. Mọi bước đạt thì **Duyệt trọn bộ**. Sửa bất kỳ ảnh hay mô tả nào sau đó làm mất phê duyệt.
5. **Phát hành các bộ đã duyệt** tạo bản mới và đưa vào phục vụ ngay. **Quay về bản này** lui về bản
   cũ. **Thu hồi** là vĩnh viễn và áp dụng cho mọi bản. Nếu bản đang chạy ghim ảnh trong release
   manifest thì cả ba nút chưa đổi gì ở API: phát hành cần release mới, thu hồi gấp phải chạy lại
   `deploy.ps1` với manifest đang chạy ([chi tiết](../ops/cd-rollback.md)). Công cụ không biết API
   đang chạy theo cách nào, nên câu báo sau mỗi nút nêu cả hai trường hợp.

Bản phát hành ở `D:/signora-derived/illustration-snapshots/`, đặt làm `illustration_dir` của API. Nó
chỉ có ảnh AI, mô tả, `entry_id`, phiên bản và hash clip nguồn; không có khung gốc, hình que, ID
người ký hay prompt.

`--report` in số bàn giao cho SN-034: số bộ đạt trên 104 từ, số ảnh sai/sinh lại, từ thiếu khung,
từ thiếu ảnh và số phút duyệt. `snapshot_sha256` là hash release manifest phải ghim;
`words_without_images` liệt kê từng từ chưa có ảnh trong bản đang chọn, xếp theo lý do.

App bỏ cả bộ và quay về clip khi một ảnh bị thu hồi, thiếu hoặc hỏng sau lúc tra cứu. Không có clip thì
app chỉ hiện thông tin của từ.

## Ghi chú kỹ thuật

- Mã ở `ml/illustrations/`: `steps` chọn mốc, `stickman` vẽ, `refs` staging và trạng thái khung,
  `jobs` hàng đợi (SQLite), `prompt` mẫu prompt, `review` quy tắc duyệt.
- Hồ sơ duyệt và snapshot dùng `signora.retrieval.review_store` và `snapshot` của SN-021.
- Ngưỡng chọn mốc là quy ước, không khớp từ dữ liệu.
- Kiểm: `pytest tests/illustrations`. Đặt `SIGNORA_TEST_DATABASE_URL` để chạy thêm phần PostgreSQL.
