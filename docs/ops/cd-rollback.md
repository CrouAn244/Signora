# Release, deploy và rollback trên laptop A

Một release ghim: mã nguồn, digest image API, bundle (digest, role, extractor) và client `.zip` nếu có. Manifest nằm ở `releases/<phiên bản>.json`, không chứa binary; schema ở `infra/release.schema.json`.

## Ra một release

1. CI xanh trên `develop`. Lấy image theo một trong hai cách:
   - CI đẩy lên GHCR: chủ repo đặt biến repo `SIGNORA_PUBLISH_IMAGE=true`; tên và digest nằm ở phần summary của job `publish-image`.
   - Build tay đúng commit đó: `docker build -f infra/Dockerfile.api --build-arg SOURCE_SHA=$(git rev-parse HEAD) -t signora-api:v1 .`, digest là `docker image inspect signora-api:v1 --format '{{.Id}}'`.
2. Tạo manifest: `python scripts/release_manifest.py create --version v1.0.0 --image <tên>@<digest> --source-sha <SHA đã build> --bundle <thư mục bundle> [--client <app.zip>] --out releases/v1.0.0.json`, rồi commit.
3. Chép bundle vào `D:\signora-releases\inbox\<bundle_version>\` (và client `.zip` vào `inbox\`). Mật khẩu đọc từ `D:\signora-releases\compose.env`, không có thì `infra\.env`.

## Deploy và lui bản

Trước lần deploy đầu phải chạy migration và nạp danh mục tra cứu (`docs/ops/chay-local.md`), nếu không API không đạt `/readyz`.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\deploy.ps1 -Manifest releases\v1.0.0.json
powershell -ExecutionPolicy Bypass -File scripts\rollback.ps1            # về bản trước
powershell -ExecutionPolicy Bypass -File scripts\rollback.ps1 -Version v1.0.0
```

`deploy.ps1` kiểm hết digest, role, extractor, SHA dựng image rồi mới đụng tới API. Sau đó nó chạy migration, khởi động lại API, chờ `/readyz` và chạy suy luận thử qua REST và WebSocket. Bước nào lỗi thì tự đưa bản cũ về, kể cả mức migration. Mỗi lúc chỉ một lượt.

| Mã thoát | Nghĩa |
|---|---|
| 0 | Thành công |
| 1 | Lỗi, đã trở về bản trước (chưa có bản trước thì API dừng) |
| 2 | Release bị từ chối, dịch vụ đang chạy không đổi |
| 3 | Đang có lượt khác |
| 4 | Không trở về được bản trước, cần xử lý tay |

Lui qua một migration sẽ chạy bước `down` của nó: bảng do migration đó tạo bị xoá và phải nạp lại từ danh mục. Nhật ký ở `D:\signora-releases\deploy.log`. Client `.zip` của từng bản nằm trong `releases\<phiên bản>\` để giải nén lại khi lui.

## CD tự động (chưa bật)

`cd.yml` chỉ chạy khi push tag `v*`. Job `verify` trên GitHub kiểm manifest, tag nằm trong `develop`, CI của `source_sha` xanh; job `deploy` cần runner nhãn `signora-local`. Runner **chưa được đăng ký**. Trước khi đăng ký, chủ repo phải làm và ghi bằng chứng:

- Giới hạn ai tạo được tag `v*` (ruleset cho tag) và ai sửa được `.github/workflows/`.
- Tạo environment `signora-local`, chỉ cho tag `v*`, có người duyệt. Nhãn runner và điều kiện trong YAML chỉ định tuyến, không phải biên bảo mật: ai đẩy được workflow lên repo đều gọi được runner.
- Chạy runner bằng tài khoản Windows riêng, không đọc được `data\`, cache DVC, hồ sơ cá nhân, Drive. Quyền dùng Docker Desktop tương đương quyền đọc mọi ổ đĩa được chia sẻ, nên phải kiểm riêng điểm này; không cô lập được thì giữ runner tắt và dùng script tay.
