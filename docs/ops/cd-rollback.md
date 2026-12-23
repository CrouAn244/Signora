# Release, deploy và rollback trên laptop A

Một release ghim: mã nguồn, digest image API, bundle (digest, role, extractor), client `.zip` nếu có và snapshot ảnh minh hoạ nếu có. Manifest nằm ở `releases/<phiên bản>.json`, không chứa binary; schema ở `infra/release.schema.json`.

## Ra một release

1. CI xanh trên `develop`. Lấy image theo một trong hai cách:
   - CI đẩy lên GHCR: chủ repo đặt biến repo `SIGNORA_PUBLISH_IMAGE=true`; tên và digest nằm ở phần summary của job `publish-image`.
   - Build tay đúng commit đó: `docker build -f infra/Dockerfile.api --build-arg SOURCE_SHA=$(git rev-parse HEAD) -t signora-api:v1 .`, digest là `docker image inspect signora-api:v1 --format '{{.Id}}'`.
2. Bấm chạy tay workflow **Build exe** trên `develop` ở đúng commit sẽ phát hành và chờ xanh, làm **trước** khi commit manifest hay gộp thêm gì (workflow chạy ở đầu nhánh). `cd.yml` từ chối tag có `source_sha` chưa qua workflow này, kể cả release không kèm client. Xem mục "Build exe trên CI".
3. Có phát hành app thì build client trên máy dev, checkout đúng commit đó và không có thay đổi chưa commit: `scripts\build_exe.ps1` (`docs/desktop/README.md`). Tự kiểm đạt thì `dist\` có `Signora-<12 ký tự đầu của SHA>.zip` và `.zip.sha256`.
4. Tạo manifest: `python scripts/release_manifest.py create --version v1.0.0 --image <tên>@<digest> --source-sha <SHA đã build> --bundle <thư mục bundle> [--client dist/Signora-<sha>.zip] [--illustrations <gốc ảnh>/snapshots/<phiên bản>] --out releases/v1.0.0.json`, rồi commit. Lệnh từ chối client khi `build-info.json` trong `.zip` ghi mã khác `--source-sha` (kể cả hậu tố `-dirty`), khi `.zip` không phải bản app đã đóng gói, hoặc khi tệp bên trong không khớp `SHA256SUMS`.
5. Chép bundle vào `D:\signora-releases\inbox\<bundle_version>\` (và client `.zip` vào `inbox\`, giữ nguyên tên). Mật khẩu đọc từ `D:\signora-releases\compose.env`, không có thì `infra\.env`.

## Deploy và lui bản

Trước lần deploy đầu phải chạy migration và nạp danh mục tra cứu (`docs/ops/chay-local.md`), nếu không API không đạt `/readyz`.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\deploy.ps1 -Manifest releases\v1.0.0.json
powershell -ExecutionPolicy Bypass -File scripts\rollback.ps1            # về bản trước
powershell -ExecutionPolicy Bypass -File scripts\rollback.ps1 -Version v1.0.0
```

`deploy.ps1` kiểm hết digest, role, extractor, snapshot ảnh, SHA dựng image và SHA build client (đọc trong `.zip`, không chỉ so hash) rồi mới đụng tới API. Sau đó nó chạy migration, khởi động lại API, chờ `/readyz` và chạy suy luận thử qua REST và WebSocket. Bước nào lỗi thì tự đưa bản cũ về, kể cả mức migration. Mỗi lúc chỉ một lượt.

| Mã thoát | Nghĩa |
|---|---|
| 0 | Thành công |
| 1 | Lỗi, đã trở về bản trước (chưa có bản trước thì API dừng) |
| 2 | Release bị từ chối, dịch vụ đang chạy không đổi |
| 3 | Đang có lượt khác |
| 4 | Không trở về được bản trước, cần xử lý tay |

Lui qua một migration sẽ chạy bước `down` của nó: bảng do migration đó tạo bị xoá và phải nạp lại từ danh mục. Nhật ký ở `D:\signora-releases\deploy.log`. Bản nào khởi động lỗi thì dòng `deploy_failed` hoặc `rollback_failed` có `api_log`: tệp chép 300 dòng cuối log của API trước khi container bị thay. Client `.zip` của từng bản nằm trong `releases\<phiên bản>\` để giải nén lại khi lui.

## Ảnh minh hoạ trong release

Trường `illustrations` của manifest là tuỳ chọn, gồm `snapshot_version` và `snapshot_sha256` (hash của `snapshot.json`, tệp này ghim hash từng ảnh). Hiện chưa có snapshot nào được duyệt, mới kiểm bằng ảnh tổng hợp.

- **Có ghim:** `deploy.ps1` lấy snapshot từ gốc phát hành ảnh (`-IllustrationDir`, mặc định `SIGNORA_ILLUSTRATION_HOST_DIR` trong `compose.env`), kiểm mọi hash rồi chép vào `D:\signora-releases\illustrations\`, là thư mục API đọc. Bấm phát hành trong công cụ duyệt **không** đổi ảnh đang chạy; phải ra release mới. API không phục vụ đúng snapshot đã ghim (kể cả image cũ chưa có `/v1/lookup/status`) thì deploy lỗi và tự lui.
- **Không ghim** (gồm mọi manifest cũ): API dùng thẳng thư mục trong `compose.env` như trước.
- **Lui bản** đưa snapshot cũ về cùng API và bundle. Bộ đã thu hồi vẫn bị chặn: danh sách thu hồi chỉ thêm và dùng chung mọi release.
- **Thu hồi gấp:** thu hồi trong công cụ duyệt, rồi chạy lại `deploy.ps1` với manifest đang chạy. Trước bước đó API vẫn hiện ảnh, vì danh sách chỉ được gộp lúc deploy và lui.
- Thiếu hoặc hỏng `revoked.json` ở gốc phát hành thì deploy và lui bản đều bị từ chối (mã 2). Mất hẳn thư mục gốc mà cần lui gấp: thêm `-IllustrationDir D:\signora-releases\illustrations` để dùng danh sách đã gộp lần trước.

## Build exe trên CI

`build-exe.yml` chạy trên máy Windows của GitHub: cài đúng `uv.lock` (nhóm `app` và `build`), tải model MediaPipe theo URL trong `README.md`, rồi gọi `scripts/build_exe.ps1` (kiểm SHA-256 model, quét tệp cấm, chạy `Signora.exe --smoke`, nén client). Smoke lỗi, hoặc `.zip` không qua được phép kiểm client của release, thì job đỏ. Phần summary ghi build ID, source SHA, SHA-256 của model, tên và cỡ client; artifact giữ `SHA256SUMS`, `build-info.json`, `smoke-report.json` trong 30 ngày.

- Job Windows chạy lâu nên chỉ tự chạy khi `develop` đổi `uv.lock`, `pyproject.toml`, phần đóng gói, `release_manifest.py`, smoke hoặc `signora.keypoints`. Các trường hợp khác bấm chạy tay.
- Bản app (khoảng 400 MB) không được đưa lên artifact. Client `.zip` của release build bằng cùng script trên máy dev; hai lần build cùng mã không giống nhau từng byte, nên chỉ so hash với `.zip.sha256` của chính lần build đó.
- Job **không** kiểm: camera thật, GPU, đường REST/WebSocket tới API (chỉ chạy khi có `SIGNORA_API_URL`), máy Windows không có công cụ dev (S29).
- Trạng thái trên GitHub: đã chạy đạt, lần gần nhất là run 51414834672 ở `3f82cc1`. Bước nén và kiểm client thêm sau lần đó, trên GitHub còn NOT VERIFIED.

## CD tự động (chưa bật)

`cd.yml` chỉ chạy khi push tag `v*`. Job `verify` trên GitHub kiểm manifest, tag nằm trong `develop`, `ci.yml` và `build-exe.yml` của `source_sha` xanh; job `deploy` cần runner nhãn `signora-local`. Runner **chưa được đăng ký**. Trước khi đăng ký, chủ repo phải làm và ghi bằng chứng:

- Giới hạn ai tạo được tag `v*` (ruleset cho tag) và ai sửa được `.github/workflows/`.
- Tạo environment `signora-local`, chỉ cho tag `v*`, có người duyệt. Nhãn runner và điều kiện trong YAML chỉ định tuyến, không phải biên bảo mật: ai đẩy được workflow lên repo đều gọi được runner.
- Chạy runner bằng tài khoản Windows riêng, không đọc được `data\`, cache DVC, hồ sơ cá nhân, Drive. Quyền dùng Docker Desktop tương đương quyền đọc mọi ổ đĩa được chia sẻ, nên phải kiểm riêng điểm này; không cô lập được thì giữ runner tắt và dùng script tay.
