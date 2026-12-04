# Plan tổng thể Signora: từ 03/12/2026 đến demo bảo vệ 09/01/2027

**Phiên bản:** m3-r3 — bản chốt sau 3 vòng Codex (03/12/2026), chờ người dùng duyệt để tách thẻ. Phân loại: [R1](master-plan-evidence/opus-r1-classification.md), [R2](master-plan-evidence/opus-r2-classification.md), [R3](master-plan-evidence/opus-r3-classification.md). Hạn bảo vệ **09/01/2027 (thứ Bảy)** theo ticket.
**Đề bài:** [ticket](master-plan-evidence/ticket.md). **Nền:** spec/plan v0.7 trong `document/docs/superpowers/`. File này **không sửa** v0.7; chỗ lệch ghi ở mục 2 thành đề xuất v0.8.
**Người:** A = Phạm Việt An (trưởng nhóm), B = Nguyễn Đăng Dương. Cân bằng giờ công, độ khó, giờ review và tải công việc theo tuần.

## 0. Nguyên tắc của plan này

1. **Không thu hẹp phạm vi.** Giữ các hạng mục v0.7 và công việc đã chốt. P0 → P1 → P2 quyết định thứ tự và cột khởi tạo thẻ. Đến 09/01, phần chưa xong ghi hướng phát triển kèm trạng thái và bằng chứng.
   - **P0** = nền tảng và luồng demo đầu tiên: audit/môi trường, smoke đóng gói, camera/file → nhận diện một từ, tra cứu, bảng tập con, Docker Compose, MLflow, pgvector và CI.
   - **P1** = nghiệm thu thiết kế: bảng 447 lớp, chuỗi có khoảng nghỉ, WebSocket + parity, `.exe` và kiểm máy sạch, unknown/từ chối, bundle app, CD local + rollback, monitoring, latency, tập ranh giới nghỉ tự quay và **minh hoạ từng bước bằng ảnh AI đã duyệt** cho từ vựng app (S35–S39).
   - **P2** = thêm seed tới đủ ba seed cho mỗi mạng trên cả hai bảng, so sánh nhiều embedding, ablation thêm điểm mặt và mở rộng danh mục minh hoạ S40. Thẻ P2 nằm cột **Backlog** trên Trello (người dùng chốt), kéo sang Todo khi P0/P1 của tuần xong. Việc mở rộng có điều kiện như PC tự host và nguồn ngoài ghi ở mục 5.
2. Mốc cứng: **demo bảo vệ 09/01/2027**. Đóng băng tính năng **20:00 ngày 04/01/2027**; 05–08/01 chỉ sửa lỗi, kiểm cuối, báo cáo, tập dượt, quay video dự phòng. 31/12–01/01 là ngày dự phòng (người dùng: không có lịch bận, làm liên tục được).
3. Giữ bất biến trong `CLAUDE.md:29–36`. Cấm mọi clip từ signer SI447-test trong học, pretrain, chuẩn hóa, calibration, chọn checkpoint/ngưỡng ở cả hai nhánh. Train-only cho fitted features, augmentation và thống kê. Validation cho chọn cấu hình/ngưỡng, test đóng băng. Tách manifest, weights, fitted state, ngưỡng, log/registry và bảng kết quả theo vai trò. Cấm đưa dữ liệu, video, keypoint, checkpoint, artifact MLflow/DVC hoặc secret vào Git; chỉ chia sẻ manifest được phép. Cấm gửi dữ liệu phiên người thật vào prompt, log và fixture test tự động. **Ngoại lệ duy nhất (03/12/2026):** S36 được gửi cho Antigravity (Gemini) từng khung VieSign thật **giữ nguyên, không che mặt** (người dùng chốt 03/12: nhiều ký hiệu kết hợp miệng, mắt, mũi) và hình người que 2D kết xuất từ keypoint cùng tư thế, chỉ để sinh minh hoạ cho entry được duyệt. Chỉ dùng clip VieSign có signer được gán **SI447-train/val** theo manifest S03. Chặn toàn bộ signer SI447-test, signer chưa gán, clip tự quay S28 và dữ liệu phiên camera. Giữ video, keypoint số, cả cache/manifest và ID người ở local; chỉ gửi đúng các khung đã duyệt. Ngoại lệ chỉ áp dụng cho lượt sinh ảnh S36, kể cả S40 đi qua đúng cổng S36; code/review/spike/test dùng fixture tổng hợp. Xem S30/S35 để kiểm điều kiện nguồn và danh sách khung được gửi.
4. Mọi số liệu trong báo cáo kèm seed, manifest hash, mẫu số; chưa chạy thì ghi NOT VERIFIED.

## 1. Hiện trạng (kiểm 03/12)

| Hạng mục | Trạng thái |
|---|---|
| Mã nguồn | Chưa có. `Signora/` đã `git init`, nhánh `master` rỗng, chưa có remote. Remote: `github.com/CrouAn244/Signora` (riêng tư) |
| Dữ liệu | Opus ghi đã giải nén 10.553 file video. Đã kiểm lại metadata ở R1. Decode, nhãn trong clip, trùng nội dung và quyền từng clip còn chờ S30. |
| Multi-VSL (checkpoint, 1.000 clip demo, mã) | Ticket ghi có checkpoint/mã và 1.000 clip demo. Bộ đầy đủ, danh sách từ và điều khoản còn thiếu theo v0.7. Xem D9. |
| VSL400 | Chưa được duyệt → không là dependency |
| Môi trường | Ticket ghi máy A hiện có Python 3.15.2, Docker 29.9.2 và RTX 5060 Laptop 8 GB. Dùng venv riêng, phiên bản cuối dựa trên S01/S33. |
| Trello | Board Signora có Backlog/Todo/In Progress/Ready for Testing/Done, rỗng |
| Yêu cầu môn | Ticket ghi chưa thấy rubric gốc. S31 đối chiếu yêu cầu học phần. Bảng v0.7 là checklist nội bộ trong lúc chờ xác minh. |

## 2. Quyết định kỹ thuật (v0.8)

| ID | Quyết định | Lý do / thay đổi so với v0.7 |
|---|---|---|
| D1 | **Đã chốt (SN-001, 03/12):** Python **3.12** (3.12.16), venv riêng, **uv**, ruff/mypy/pytest; PyTorch stable **2.11.0+cu128** chạy RTX 5060 (sm_120). Phiên bản pin ở `plan/sn-001-evidence/pip-freeze.txt`, client .exe xác nhận lại ở SN-010 | Chứng minh host CUDA và Linux API CPU với cùng dependency contract. Pin stable build có hỗ trợ Blackwell sau smoke, không mặc định nightly. [Google AI Edge](https://developers.google.com/edge/mediapipe/solutions/setup_python), [PyTorch](https://pytorch.org/get-started/previous-versions/) |
| D2 | Monorepo theo Q9: một `pyproject.toml`, nhóm phụ thuộc theo app/API/ML/dev, dùng chung `signora.keypoints/contracts/segmentation` | S02 dựng/smoke từng profile đích, khóa cách resolve CPU/CUDA và test runtime không kéo nhóm train. Parity chứng minh ở S18. |
| D3 | **Đã chốt (SN-001, 03/12):** MediaPipe **1.2.3 Tasks HolisticLandmarker** (asset có hash). Trên 12 clip train: bắt tay ngang Pose+Hand, nhanh hơn (21 so với 28 ms/frame), có thêm điểm mặt. Model nạp qua `model_asset_buffer`; tiến trình phải chạy với cwd không dấu (xem `plan/sn-001-evidence/smoke.md`). Cache giữ đầy đủ đầu ra landmark của extractor đã chọn. Contract `kp-v1` và mô hình chính dùng projection 67 điểm (25 pose + 21 mỗi tay), mask, confidence nếu có và timestamp. Điểm mặt là ablation P2 (Q7, S34) | S04/S05 khóa thứ tự điểm, trái/phải, đơn vị/gốc tọa độ giữa nguồn pose/hand, mode, orientation, timestamp và quality-mask. Cache có schema riêng, không lưu frame/ảnh. Extractor nhận frame chưa lật. |
| D4 | Đề xuất gốc giữa hai vai, tỷ lệ theo khoảng cách vai, nội suy theo timestamp có mask, T=32 SVM/T=64 mạng | S07 định nghĩa vai mất/trùng, khoảng trống dài và tọa độ không hữu hạn; kiểm trường hợp clip quá ngắn/dài, không cắt im lặng. Scaler/PCA và fitted state chỉ học train. Thông số cụ thể kiểm ở S07. |
| D5 | **Đã duyệt (Q1):** tập con evaluation = **94 lớp** theo quy tắc train ≥ 6, val ≥ 2, test ≥ 2 trên metadata, khóa trước huấn luyện. Nếu S30 làm lớp nào rớt điều kiện thì ghi count trước/sau và hỏi người dùng | Thay "20–50" của v0.7. Giữ bảng SI447 đủ 447 lớp. Không trình bày 94 lớp là bộ từ đủ giao tiếp. |
| D6 | **Đã duyệt (Q1):** app = 94 lớp lõi + từ bổ sung chọn trong 10 ứng viên sau S30 audit. Mười từ đã đếm là ứng viên; `bệnh_viện` là nhãn nguồn, `bệnh viện` là dạng hiển thị | Giữ nhánh riêng, ứng viên bổ sung lấy từ signer train/val đã gán khi học. App-dev khóa trước fit và test chỉ chấm cuối. S03/S14. |
| D7 | **Q8:** REST `POST /v1/recognize` cho một đoạn/file, WS `/v1/stream` cho chuỗi. Cùng contract và lõi inference/segmentation. Trên dây dùng float32 little-endian base64 và mask bitset base64 | Mỗi frame: 804 byte điểm → 1.072 ký tự base64, mask 9 byte → 12 ký tự. S05 đo JSON byte thực và khóa trần; S18 giữ oracle offline trên cùng input sau giải mã. |
| D8 | Exact/longest-match → BM25 (`rank_bm25`) → embedding `intfloat/multilingual-e5-small` (ứng viên 384 chiều) trong pgvector | S16 pin revision/hash, tiền tố query/passage, cách tokenize/giữ dấu và chính sách ứng viên semantic. Chất lượng tiếng Việt và chi phí CPU/RAM cần đo. [Model card](https://huggingface.co/intfloat/multilingual-e5-small) |
| D9 | Giữ quyết định v0.7: không đưa Multi-VSL vào huấn luyện/demo. Theo spec, bộ đầy đủ, danh sách từ và điều khoản chưa công khai. Checkpoint/demo không chứng minh tương thích với pipeline MediaPipe hoặc quyền dùng | Chỉ xem xét thí nghiệm riêng khi xác minh được quyền, bảng nhãn, đầu vào và split. |
| D10 | MLflow/PG trong Compose và artifact volume. Bundle thư mục gồm weights, mapping, chuẩn hóa, ngưỡng, cấu hình phân đoạn, schema và extractor asset hash. Registry namespace riêng theo eval-subset, eval-447, app-demo | S08 thử đăng ký/tải lại local và kiểm provenance. Release pin phiên bản model và hash. Alias chỉ dùng chọn phiên bản, không đổi role và không thay release đã pin. |
| D11 | **Q9:** DVC quản lý manifest/split/cache tại `D:/signora-dvc-remote` trên A, ngoài Git. Chỉ chia sẻ bundle suy luận đã duyệt và SHA-256 cho B qua Drive riêng tư của nhóm theo S08 | Git giữ cấu hình/con trỏ và manifest được phép chia sẻ nếu không DVC-track. Video gốc chỉ tham chiếu checksum. S03/S06B kiểm ignore và restore local; bundle tải về phải khớp digest tin cậy lấy từ manifest bàn giao đã duyệt. |
| D12 | **Q4:** CI chạy trên GitHub-hosted; CD dùng self-hosted runner Windows trên laptop A, nhãn `signora-local`, kích hoạt `cd.yml` khi push tag `v*`. Script local một lệnh là dự phòng | Chỉ bật runner sau khi S21 chứng minh phạm vi workflow/ref tin cậy và cách ly dữ liệu/quyền trên host. Đăng ký runner do chủ repo thực hiện hoặc duyệt ở S21. S31 xác nhận CD local với giảng viên. |
| D13 | Monitoring API qua Prometheus/Grafana, dashboard được provision | S22 kiểm scrape/series từ phiên thật, giới hạn nhãn và không log nội dung phiên. |
| D14 | **PyInstaller onedir** (Q9) kèm asset extractor. Phát hành cả thư mục chứa `.exe` và phụ thuộc | S33 spike tuần 1, S20 build release, S29 kiểm bản cuối trên Windows/VM không Python dev cùng backend local. Không kèm video/trọng số train/secret. [PyInstaller](https://www.pyinstaller.org/en/stable/usage.html) |
| D15 | Nhánh `develop` là nhánh chính; mỗi thẻ có nhánh/worktree/bằng chứng theo `CLAUDE.md:22,39`, dùng slug `sn-003-<tên-ngắn>`; tiêu đề commit có hậu tố `(SN-003)` | Nối remote và push đã được duyệt (Q5). `SN-003` chỉ minh họa, mã thực gán từ `SN-001`. |

## 3. Kiến trúc và cấu trúc repo

```text
Signora/
  pyproject.toml, uv.lock, .python-version, ruff/mypy config
  src/signora/
    keypoints/      extractor dùng chung (MediaPipe), schema v1, asset hash        [A]
    contracts/      pydantic: KeypointSequence, SegmentResult, VersionInfo, Lookup* [B, A review]
    features/       chuẩn hoá, resample, đặc trưng SVM                              [A]
    segmentation/   state machine khoảng nghỉ (dùng chung offline/live)            [A]
    retrieval/      chuẩn hoá văn bản, longest-match, BM25, embedding             [B]
    bundle/         đọc/ghi gói suy luận + kiểm tương thích                        [A]
  ml/               data adapter/manifest, train SVM/GRU/TCN/ST-GCN, eval           [A]
  services/api/     FastAPI: version/health/ready, recognize, stream, lookup, media, metrics [B]
  apps/desktop/     PySide6: camera worker, overlay, 3 tab (Một từ, Chuỗi, Tra cứu)  [B]
  infra/            compose.yaml, Dockerfile.api, prometheus, grafana, init SQL     [B]
  scripts/          extract_batch, benchmark, build_exe, deploy.ps1, rollback       [A/B]
  manifests/        manifest split/vocab/unknown, nơi track theo D11             [A]
  releases/         release manifest JSON (không binary)                           [B]
  tests/            unit, contract, parity, api (Postgres thật), app smoke
  docs/             data card, model card, kiến trúc, hướng dẫn chạy
```

Luồng:
- **Ký hiệu → chữ:** camera (OpenCV, thread riêng) → frame gốc → `signora.keypoints` → (preview lật gương chỉ để hiển thị) → REST/WS → API: chuẩn hoá + phân đoạn + model → `SegmentResult` → thẻ từ trên UI → ghép câu bằng quy tắc → người dùng xác nhận.
- **Chữ → ký hiệu:** ô nhập → `POST /v1/lookup` → longest-match/BM25/embedding (pgvector) → `matches[]` + `unsupported_parts[]` → UI tô phần chưa hỗ trợ, phát clip qua `GET /v1/media/{entry_id}` (volume chỉ đọc, bind 127.0.0.1).
- **Phiên bản:** app gọi `GET /v1/version` lúc khởi động; handshake WS kiểm lại cùng ma trận. Pin bundle đang dùng cho cả phiên. Từ chối API/client/schema/extractor/role không tương thích và hiện lý do.

## 4. Hợp đồng (chốt trong S05, trước khi A/B code song song)

Giữ bảng "Hợp đồng tích hợp v0.7" (plan v0.7). Cụ thể hoá:
- `KeypointSequence` có `schema_version="kp-v1"`, `extractor_version`, `fps_nominal` và `frames[]`. Frame có `seq`, `t_ms`, `points_b64` và `mask_b64`. Trên dây dùng base64 chuẩn có padding khi cần, điểm float32 little-endian theo landmark rồi x/y/z. Bit i trong mask ứng với landmark i, bit thấp trước, bit dư bằng 0. Sau giải mã mới tạo `float32[67][3]` và `bool[67]`. Confidence nếu có phải được khóa kiểu/shape/encoding trong S05 và tính vào kích thước wire.
- `SegmentResult`: `session_id, segment_id, t_start_ms, t_end_ms, status, label_id, label_vi, score, top_k, bundle_version, model_role, data_tier, timing`. Version/handshake công bố vocabulary version, training manifest hash, API/client/schema/extractor compatibility và bundle/role. `invalid_input`/uncertain có quy tắc trường vắng rõ ràng.
- Trần đề xuất ≤900 frame cho REST một đoạn và ≤2 MB body cần được đo trong S05. S05 chốt giới hạn riêng cho body REST, message/chunk WS và tổng phiên; giới hạn byte thực trước giải mã và kích thước giải mã đúng 804/9 byte mỗi frame. Trả mã lỗi theo contract cho payload sai/quá trần hoặc clip cần lượt khác; không cắt thầm.
- WS: `hello` → `hello_ack|incompatible`, `start`, `frames`, `end/flush`, `cancel`, `reset`; server trả `segment/error/closed`. Frame/chunk có session ID, seq, timestamp đơn điệu và gap signal. Khử trùng theo `(session_id, segment_id)`; kết nối lại mở phiên mới.
- Lookup: như v0.7 (`matches[]` có offset, `entry_id`, `variants[]`, `video_url|null`, `attribution`, `rights_status`, `score`, `match_type ∈ {exact, longest, bm25, semantic}`; `unsupported_parts[]{start,end,text,reason}`).
- Lookup luôn giữ tách video và ảnh minh hoạ. `illustrations[]` mặc định rỗng. Khi có bộ đã duyệt, mỗi bước có `illustration_set_version`, `step_index`, `step_count`, mô tả và URL local theo hợp đồng S39. Gắn bộ với entry/biến thể và clip nguồn tương ứng, không tự gắn minh hoạ sang biến thể khác.

## 5. Danh sách việc

Ký hiệu: **ID · Chủ trì · Ưu tiên · Ước lượng giờ người · Phụ thuộc**. ID S.. dùng để theo dõi trước khi gán SN-XXX; M3 là cổng tích hợp. Thẻ có đầu ra, phụ thuộc, nghiệm thu và bằng chứng; việc chỉ làm hồ sơ dùng checklist. Sau khi duyệt plan, P0/P1 vào Todo, P2 khởi tạo ở **Backlog** theo Q6 và vào Todo khi P0/P1 tuần đã xong. Phần mô tả giữ tên B, assignee của B để trống theo ticket. Giờ máy/review tính riêng.

### Giai đoạn 0: Nền tảng (tuần 1: 03/12 – 07/12)

**S01 · A · P0 · 3h · —  Môi trường và smoke test**
- Dựng venv riêng, thử cài nhóm phụ thuộc dự kiến trên Windows và pin nguồn wheel host CUDA/container CPU. Giữ Python mặc định.
- Smoke: Tasks chạy Pose/Hand với fixture tổng hợp, PySide6/OpenCV mở camera, PyTorch stable chạy phép toán CUDA và một bước forward/backward đại diện có đồng bộ. Ghi wheel, runtime, driver, tên GPU, VRAM và lệnh tái lập.
- Đầu ra: `plan/S01-evidence/smoke.md` (phiên bản, lệnh, kết quả). Chốt D1/D3 và ghi lệnh lint/typecheck/test vào `CLAUDE.md`.
- Nghiệm thu: có log pass/fail từng target, cặp phiên bản được pin sau S33 hoặc blocker cụ thể. Thử stable wheel hỗ trợ Blackwell trước, đổi ứng viên Python nếu cần; nếu GPU chưa đạt, đo CPU và dự báo lại lịch train trước khi cam kết.

**S31 · B · P0 · 2h · —  Xác nhận học phần và hồ sơ**
- Lập bảng yêu cầu → thẻ → bằng chứng. Xác nhận với giảng viên rubric, CD local/đích tách biệt, Ops, quy định AI, mẫu nộp và giờ nộp. Lưu nguồn hoặc NOT VERIFIED kèm người theo dõi. Nếu môn bắt buộc đích triển khai khác laptop, báo người dùng trước S21.

**S30 · A · P0 · 6h · —  Audit nguồn, clip và provenance (B kiểm quyền phát)**
- Lập báo cáo audit: mở ≥10 clip đại diện nhiều lớp/signer, MP4/WebM, gồm mẫu dài. Kiểm decode, orientation, nhãn/file, ID thiếu, checksum trùng byte và dấu hiệu trùng cùng nguồn/khác mã hóa, 38 file chênh và video chưa nhãn. Đánh dấu nghi vấn và cách xử lý, giữ nguyên `data/`. Không xác nhận danh tính hay nhãn ngôn ngữ ngoài mức nhóm tự đối chiếu.
- Việc mở/xem clip do **A tự làm bằng mắt**; agent AI chỉ chạy script decode/hash/đếm, không đưa frame/ảnh/keypoint vào prompt.
- Ghi riêng căn cứ học/quyền phát và attribution. **Q11 = (a):** mọi clip VieSign hợp lệ (decode được, có nhãn) được phát trong demo local học tập, ghi công VieSign-10K + nguồn YouTube/QIPEDC, `rights_status = "chưa xác minh từng clip, chỉ demo học tập local"`; không phân phối, không đóng gói video vào `.exe`/image/release. Q2 duyệt chép clip sang máy B trong thư mục riêng, ngoài Git. Không tải lại dữ liệu.
- S30 ghi riêng điều kiện sử dụng cho phát local theo Q11 và điều kiện gửi khung VieSign (giữ nguyên mặt) đến tài khoản Antigravity thực tế. A kiểm điều khoản nguồn, cài đặt sử dụng dữ liệu/lưu hội thoại của tài khoản và ghi căn cứ theo lô trước khi bật S36 với ảnh thật. Trường hợp chưa có căn cứ gửi, giữ clip theo luồng phát local Q11 và đánh dấu minh hoạ chưa đủ điều kiện. Không lấy quyền phát local làm căn cứ gửi Google.
- Cổng S03/S06A/S06B: lưu inventory/checksum và đối chiếu đủ SI447. Nếu lỗi làm thiếu lớp hay lệch protocol, ghi count trước/sau và xin quyết định trước train; không tự bỏ clip hoặc tuyên bố benchmark đủ. S16 nhận quyền và metadata từ S30.

**S02 · B · P0 · 3h · S01 (phiên bản Python)  Scaffold repo + CI tối thiểu**
- Tạo nhánh `develop`, cấu trúc mục 3, `pyproject.toml` + `uv.lock`, ruff/mypy/pytest chạy được với 1 test mẫu; README chạy dev.
- GitHub Actions `ci.yml`: ruff, mypy, pytest trên ubuntu + windows (job Windows chỉ test nhẹ).
- Q5 đã duyệt nối `origin` và push `develop`. Bàn giao scaffold local trước, sau đó xác minh CI theo SHA đã push.
- Nghiệm thu: lint/typecheck/test xanh, fixture sai làm test đỏ và ignore chặn artifact theo `CLAUDE.md`. Smoke profile Windows app/ML và Linux API CPU. CI chạy trên GitHub-hosted, build thử image API với fixture khi S09/S11 sẵn sàng và kiểm image không chứa dữ liệu thật; S20 build thử client. S21 ghép provenance hai artifact vào release.

**S03 · A · P0 · 5h · S02 local, S30  Adapter dữ liệu, manifest, split, vocab**
- `ml/data/viesign.py`: đọc `ISLR_447classes_4252videos.csv` (cột `split`) và `ISLR_447_all_rows.csv` (cột `split_signer_independent`), không tự chọn cột `split` chung.
- Sinh manifest canonical (ID/file/nhãn nguồn/label ID/Signer/CSV+cột nguồn/partition/hash/provenance/rights) và vocab tập con/app theo Q1. Tách `evaluation-subset`, `evaluation-447`, `app_demo` ở manifest. Lập unknown val/test riêng từng vocab: khóa quy tắc/seed/ID/hash cho 72 lớp giao ở 447; lọc khỏi từng pool mọi lớp known của chính vocab đó, đặc biệt lớp bổ sung app. Dùng 891/443 làm ví dụ lịch sử, đếm lại sau freeze.
- Test: 2.344/1.021/887 mẫu, 25/13/12 signer, giao signer = 0; đối chiếu bộ khóa CSV và `validation_checks.csv` bằng đếm độc lập. Kiểm file/ID/checksum và lineage bản sao/augmentation; chặn signer test ở mọi đường học/chọn ngưỡng, signer chưa gán và SI447-val core khỏi app-train. Unknown val/test không giao signer/lớp/clip. Đưa lỗi audit về S30 nếu số canonical hợp lệ thay đổi.
- Tạo con trỏ DVC cho manifest được quản lý, script kiểm clean checkout + restore từ remote local đã duyệt. Không track kép bản dữ liệu cùng đường dẫn.
- Test dùng CSV tổng hợp nhỏ cho logic; chạy kiểm số thật trên CSV thật là script riêng (không đưa nội dung CSV vào prompt agent ngoài tên cột/số đếm).

**S04 · A · P0 · 4h · S01, S02 local, S05 contract  Package `signora.keypoints`**
- Package xuất đầy đủ landmark/mask/confidence/timestamps do extractor đã chọn cung cấp, rồi projection 67 điểm theo S05 cho `extract_frames`/`extract_video` ở app. Ghi nguồn, hash, version, cấu hình/mode và mapping cache → contract. Cache schema độc lập với schema wire.
- Frame gốc chưa lật, mask/confidence, handedness và reset theo clip/phiên. Kiểm timestamp thực của decoder, policy fallback fps/gap và báo lỗi clip bất hợp lệ; dùng cùng contract với offline/live.
- Test shape/order, handedness/overlay đối chiếu preview, mask/gap/timestamp/reset, đường dẫn có dấu dùng fixture tổng hợp. B kiểm adapter camera/file. Test projection từ cache tổng hợp so với cùng landmark qua client, gồm điểm bị che, trái/phải và thứ tự.

**S05 · B · P0 · 5h · S01 quyết định sơ bộ, S02 local (A review)  Package `signora.contracts`**
- Pydantic model mục 4, ma trận client/API/extractor/bundle role, JSON schema và bundle interface/fixture tổng hợp cho S09. Khóa contract lõi trước S04/S09, ghi thay đổi bắt buộc từ S33 trước khi trích rộng.
- Test vector byte chuẩn độc lập với codec (giá trị âm/dương, little-endian, bit mask biên). Round-trip chính xác cho float32 và mask; từ chối base64 sai/padding sai, byte count sai, bit dư, NaN/Inf, seq/timestamp sai, payload quá giới hạn và version lệch. Đo byte body/chunk theo schema đầy đủ, kể cả confidence nếu dùng, với clip dài/frame-rate biên. Ghi trần thực thi và cách API báo lỗi trước khi khóa contract.

**S06A · A · P0 · 3h + máy · S03, S04, S33  Benchmark extractor và cache lõi M3**
- `scripts/extract_batch.py`: benchmark ≥50 clip gồm MP4/WebM, clip tới khoảng 14,32 giây; ghi fps/thời lượng/mất điểm/RAM/clip lỗi, dự báo wall-clock theo tổng độ dài + số worker và thời gian chạy lại. Sau đó trích phần train/val lõi cần cho SVM M3.
- Cache ngoài `data/` và Git, chỉ ở A. Key/cache manifest pin source hash, extractor/version/asset/config/mode và cache schema; lưu đủ landmark, mask/confidence/timestamp và projection version. Đo dung lượng/RAM, pin quyền thư mục, hỗ trợ resume/checksum. Test ngắt rồi tiếp tục trên fixture, schema cũ khác role không được trả thành cache hit cho artifact không tương thích.
**S06B · A · P0 · 2h + máy · S06A  Hoàn thiện cache theo các manifest đã khóa**
- Bổ sung train/val 447, app, unknown; giữ test trong đường chấm S32, thư mục/quyền theo role. 7.664 là số dòng toàn all_rows, không dùng làm số công việc mặc định. Log tổng clip duy nhất cần trích, số đạt/lỗi theo partition, kiểm hash và DVC restore. Cache chỉ dùng extractor đã cố định, không dùng thống kê test cho feature/model. Remote DVC ở A giữ cả cache mặt nếu có như dữ liệu dẫn xuất người thật, không đồng bộ sang Drive/B. Tập test chỉ dùng ở S32. Khi S03 khóa vocab app, ghi các clip ứng viên tham chiếu S35 từ pool signer-train/val, gồm từ bổ sung; dùng chung cache extractor hoặc trích thêm theo danh sách A duyệt. Dữ liệu chỉ dùng cho minh hoạ không vào fitting hay chọn ngưỡng.

**S33 · B · P0 · 4h · S01, S05 bản sơ bộ  Spike `.exe` camera/player và asset**
- Dựng bản onedir tối thiểu với extractor có hash, camera, QtMultimedia và clip tổng hợp MP4/WebM trên máy Windows không Python dev hoặc VM phù hợp, gồm đường dẫn có dấu. Ghi mô hình, DLL/codec, lệnh build, ảnh/log dùng fixture và lỗi còn lại. S33 chặn việc trích hàng loạt nếu thay extractor/schema. Chốt phương án đóng gói với A trước M3.

### Giai đoạn 1: M3 một từ chạy thông (tuần 2: 08/12 – 14/12)

**S07 · A · P0 · 5h · S06A, S11 tracking  Chuẩn hoá + SVM baseline + MLflow tracking**
- `signora.features`: resample/mask D4 và đặc trưng SVM theo thời gian. Test vai mất, gap dài, clip tĩnh/ngắn/dài, leakage scaler/PCA và cùng chuỗi qua hai đường inference. Augmentation train-only, không lật ngang.
- Công bố grid C/gamma, chọn trên val macro-F1. Làm tập con đã duyệt trước cho M3; run SVM-447 dùng S06B trong S12. Nếu score chưa hiệu chuẩn, ngưỡng demo cố định phải có tên, lý do và ghi là heuristic.
- Đầu ra: cấu hình/feature pin, artifact SVM, metric validation và logs có seed/manifest hash/SHA/mẫu số/thiết bị. Test cuối thuộc S32.

**S08 · A · P0 · 3h · S07, S11 tracking  Bundle suy luận + registry**
- `signora.bundle`: ghi/đọc thư mục bundle (D10) + `bundle.json`; đăng ký MLflow model version + alias.
- Test: bundle thiếu file, schema/hash/role lệch → lỗi rõ; tải lại từ registry cho cùng dự đoán fixture. Ghi vocabulary version, training manifest, threshold provenance, config và lệnh tái lập. Cho phép checkpoint evaluation-train sang app một chiều theo v0.7 sau freeze; test guard chặn hướng ngược.
- Bàn giao cho B gói suy luận tối thiểu được A duyệt: weights/normalizer, mapping/ngưỡng/cấu hình và provenance cần để chạy. Loại cache/keypoint, raw video, ảnh, sample kèm bundle, manifest cấp clip/signer, checkpoint train/debug và secret. Drive chỉ chia sẻ đích danh A/B. B đối chiếu digest với release manifest hoặc biên bản bàn giao từ A qua kênh tin cậy trước deserialize; chặn digest/role/extractor lệch, chỉ tải artifact của nhóm đã duyệt. Fixture tổng hợp có đầu ra mẫu dùng kiểm cùng bundle tại A/B; A kiểm thêm phiên thực được phép và cung cấp số tổng hợp.

**S09 · B · P0 · 5h · S05, S11 cho kiểm tích hợp  API FastAPI lõi**
- `/v1/version`, `/healthz`, `/readyz` kiểm bundle thật và dependency cần thiết. Cổng nhận diện một từ theo D7. Validate đầu vào, trả `accepted/uncertain/invalid_input` theo rule đã pin; đóng băng bundle theo phiên.
- Contract fixture tổng hợp từ S05 cho phép làm API trước S08. Test version lệch, bundle hỏng và DB hỏng làm readiness fail, invalid_input; log JSON không chứa khung hình/keypoint/nội dung phiên.

**S10 · B · P0 · 8h · S04, S05  App desktop khung + tab "Một từ"**
- Cửa sổ chính 3 tab; worker camera QThread (OpenCV), preview lật gương, overlay keypoint đúng phép đổi toạ độ; nút Bắt đầu/Kết thúc lượt; tab nhận file video.
- Worker mạng không chặn UI; timeout, huỷ, thử lại; camera bị Windows chặn → hướng dẫn; kiểm `/v1/version` khi mở.
- Hiển thị nhãn, điểm mô hình/top-3, sửa/xóa/xác nhận lượt. Kiểm hủy/timeout loại kết quả đến muộn và dọn file tạm khi hủy/lỗi.
- Test: pytest-qt cho logic worker (camera giả), không cần camera thật; chạy thật có ảnh chụp màn hình.

**S11 · B · P0 · 4h · S02 local  Docker Compose lõi và MLflow cho A**
- Dựng Postgres/pgvector và MLflow tracking trước để S07/S08 dùng. Tiếp theo ghép API khi S09 sẵn sàng. Bind loopback các cổng cần thiết, cô lập DB, mount media chỉ đọc theo danh mục đã cho phép; `.env.example` không secret. Với hai máy, B dùng fixture local; B bàn giao compose cấu hình theo D10 để A tự chạy MLflow/DB loopback trên A cho S07/S08. Kiểm endpoint thật từ máy A, không dựa vào cổng trên máy B.
- Nghiệm thu ngay phần nền: MLflow log/registry chạy thật, migration lên → xuống → lên với pgvector thật. S09 kiểm API readiness bằng Compose. Ghi cách chạy runtime với bundle pin, log lỗi và cấu hình tái lập.

**M3 · A + B · P0 · 2h mỗi người · S07–S11, S33  Chạy thông một từ** (mục tiêu 12/12, chậm nhất 14/12)
- B build client onedir dựa S33 và S10. Kiểm camera/file → `.exe` → API Docker → SVM thật → thẻ UI. Ghi phiên/clip được phép, phiên bản, đúng/sai và latency đầu tiên. Bản source giúp chẩn đoán; cổng M3 đạt khi bản đóng gói chạy. Không chờ S12–S14 hoặc VSL400. Chạy camera người nhóm có đồng ý hoặc file được phép thuộc train/val; không dùng SI447-test để dò hướng ảnh, tư thế, ngưỡng hay chọn clip demo. Chạy bộ test parity cố định từ fixture; smoke người thật ghi trạng thái/latency tổng hợp.

### Giai đoạn 2: Đủ tính năng (tuần 3–4: 15/12 – 30/12)

**S12 · A · P0 · 9h + máy · S07, S06B  GRU, TCN, ST-GCN và ma trận SI447**
- Ba mạng nhỏ dùng chung train loop, công bố graph/edge ST-GCN, ngân sách cho mỗi vocab/mạng, early stopping theo val macro-F1. Smoke forward/backward, overfit fixture nhỏ, kiểm cả label map 447/tập con trước full run.
- Run SVM-447 và một seed cho mỗi mạng trên hai vocab. Validation mới dùng chọn kiến trúc/hyperparameter/checkpoint. S26 chạy seed còn lại, S32 mới sinh bảng test.
- Bàn giao config, checkpoint và log từng run theo role (seed, code/data/feature hash, thời gian, VRAM). Đo một run đại diện rồi cập nhật lịch 18 run mạng (3 mạng × 2 vocab × 3 seed), thêm 2 baseline SVM và run app; tính retry và lịch máy. Giữ job chưa xong với trạng thái rõ.

**S13 · A · P1 · 4h · S12, S03  Unknown và khóa ngưỡng evaluation**
- Chọn cấu hình/ngưỡng theo val in-vocab + unknown val từng vocab/mạng. Pin quy ước score, FAR/coverage, quy tắc calibration và log nguồn threshold. Kiểm manifest chống rò, khóa trước S32. Test fixture mô phỏng known/unknown và threshold, không dùng test để chỉnh.

**S14 · A · P1 · 5h · S12, S13, S03  Bundle app_demo**
- Chọn kiến trúc bằng validation sau khi khóa cấu hình evaluation. App-dev giữ trước lần fit cuối từ pool signer train/val, tách signer nếu đủ và ghi giao theo từng lớp. Kiểm S03 cấm SI447-val core vào app-train và cấm mọi signer SI447-test ở các bước học. Nếu không đủ dev độc lập, dùng lựa chọn cố định/kế thừa ghi heuristic chưa hiệu chuẩn theo v0.7, báo riêng giới hạn và không để test quyết định.
- Khóa bundle/threshold/app-test riêng. Báo core và bổ sung tách biệt ở S32: lớp có test, bạn/muốn/ai demo-only nếu được chọn, clip/signer/mẫu số/độ phủ. Đếm lại sau chọn vocab. Lớp nhà có 5 clip fit tiềm năng từ 1 signer-val; không thể đồng thời giữ người đó ở dev riêng và fit lớp nhà từ pool hiện có.

**S15 · A · P1 · 6h · S07, S28 phần val  Phân đoạn khoảng nghỉ và bộ chuỗi tổng hợp**
- Xây state machine chờ/hoạt động/nghỉ ứng viên/kết thúc, hysteresis và min/max độ dài. Khởi động bằng fixture sau S07, khóa tham số bằng val sau khi có annotation S28.
- Tạo manifest chuỗi tổng hợp cùng partition, ghi nguồn clip/độ dài/ngắt/lặp và dung sai ranh giới. S32 báo boundary P/R/F1, false emission, số cắt thừa/thiếu, WER thô với I/D/S và mẫu số. Tập nghỉ tự quay chấm ranh giới riêng, không chấm nhãn ngôn ngữ.
- Test: giữ tĩnh, mất tracking ngắn, từ lặp có nghỉ → 2 đoạn, end/flush.

**S16 · B · P0 · 8h · S05, S11, S30 (danh mục clip hợp lệ)  Tra cứu chữ → video + pgvector**
- `signora.retrieval`: chuẩn hoá giữ dấu + offset, longest-match từ điển 1.182 nhãn (nhãn nguồn dạng `tự_tin` → `tự tin`), BM25, embedding e5-small (tiền tố `query:`/`passage:`), bảng `entries` pgvector.
- Seed catalog có nhãn nguồn, ID biến thể/vùng nếu biết, attribution, quyền và asset revision/hash. Endpoint media phục vụ entry có trong danh mục S30 (theo Q11-a) và đường dẫn nằm trong volume; entry lỗi decode/thiếu file giữ metadata và `video_url=null`. Khi chưa có S39, trả `illustrations=[]` để S16/S17 nghiệm thu độc lập. S39 bổ sung lookup cho bộ ảnh hoàn chỉnh đã được S38 duyệt. Test PostgreSQL/pgvector thật, seed lại không trùng, không tải model từ mạng khi đang demo, entry chưa được phép/thiếu clip và trường hợp đường dẫn không hợp lệ.
- B làm bộ ~100 truy vấn, A review expected IDs/offset. Tách dev/test trước tuning, đo top-1/Recall@5 và OOD/từ chối cho exact/BM25/embedding. Kiểm đa âm tiết, NFC/không dấu, phủ định, số, biến thể/đồng âm và ngoài miền. Semantic chỉ là ứng viên cần xác nhận, giữ mọi span chưa hỗ trợ theo offset văn bản gốc.
- Ghi công mức bộ dữ liệu + nguồn YouTube/QIPEDC + `rights_status` (chưa xác minh từng clip, chỉ demo học tập local).

**S17 · B · P0 · 5h · S10, S16  App: tab Tra cứu + trình phát**
- Ô nhập, thẻ theo đoạn gốc, tô phần chưa hỗ trợ, xác nhận ứng viên semantic, chọn biến thể, QtMultimedia phát từng clip và hiện nguồn/quyền. Test UI cho lỗi mạng, file Unicode, chưa được phép, quyền thiếu, codec lỗi và không tự thay từ.

**S18 · B · P1 · 7h · S09, S15 state machine  WebSocket streaming + parity**
- `/v1/stream` theo mục 4; bounded queue + backpressure; frame gap được ghi nhận; session mới khi kết nối lại.
- Harness đưa cùng fixtures qua byte codec REST và WS, kể cả mask, timestamp/gap và end. So tensor/validity sau giải mã với fixture float32, rồi replay cùng sequence qua offline state machine và WS chunk 1/7/30. So ranh giới, nhãn và status; so score với dung sai đã khai báo nếu cần. REST một đoạn kiểm cùng lõi model; offline state machine là oracle phân đoạn. Test overflow, reset/cancel/flush, reconnect, stale/duplicate, đổi bundle giữa phiên, từ lặp có ngắt và input base64 lỗi. Chạy lại sau khi khóa phân đoạn.

**S19 · B · P1 · 5h · S10, S18  App: tab Chuỗi ký hiệu**
- Thẻ hiện ngay khi server chốt đoạn; `?` + top-3 để chọn/làm lại/xóa; khử trùng theo (session, segment). Hiện chuỗi gốc riêng và câu có quy tắc khoảng trắng, viết hoa, dấu câu; người dùng sửa/xác nhận. Test từ lặp, thẻ đến muộn sau hủy, luật giữ thứ tự và nút xác nhận.

**S20 · B · P1 · 4h · S33 cho build sớm, S17/S19/S39 cho release đầy đủ  Đóng gói `.exe`**
- `scripts/build_exe.ps1` tạo cả thư mục onedir, pin asset và checksum, CI Windows build thử trước tag. Nghiệm thu release trên máy dev, kiểm artifact không có dữ liệu người thật/trọng số train/secret và bàn giao cho S29. Xuất checksum, build ID và source SHA trên CI; nghiệm thu từ cả thư mục onedir đúng release. S11/API CI xuất image digest từ cùng SHA và ghép với S21.

**S21 · B · P1 · 9h · S11/S08 cho pipeline thử; S14/S20 cho release app đầy đủ; A duyệt cấu hình runner  CD local + rollback**
- Dựng pipeline sớm bằng fixture. CI hosted build image/client và ghi build provenance theo cùng SHA đã review. Release manifest bất biến pin SHA, client/asset checksums, API image digest, model role/version/hash và schema/extractor. CD chỉ nhận tag/release đã duyệt khi artifact nguồn đúng SHA và CI xanh, không build lại bằng mã chưa duyệt trên A. Chuẩn bị artifact đủ rồi mới deploy, xử lý một lượt deploy tại một thời điểm và giữ bộ trước. Với luồng minh hoạ, pin version/hash snapshot đã duyệt trong release manifest. Chuẩn bị data volume local read-only cho ảnh sinh đã duyệt và metadata phục vụ, tách staging/DB duyệt; rollback phục hồi snapshot trước cùng API/client. Không đưa ảnh tham chiếu, clip/video gốc, cache hoặc hàng đợi duyệt vào artifact/CI/Drive.
- Với runner trên A, kiểm cài đặt repo thực tế trước đăng ký: chỉ workflow/ref deploy tin cậy được dispatch vào runner, giới hạn người tạo/sửa tag và workflow release, mọi PR/fork/CI chạy GitHub-hosted. Nhãn runner và điều kiện trong YAML chỉ định tuyến/chọn sự kiện. Pin action bên thứ ba bằng commit SHA, token tối thiểu chỉ đọc khi đủ, không lưu token đăng ký hoặc credential cá nhân vào repo/log/workspace job.
- Chạy runner bằng danh tính riêng đã kiểm quyền, không dùng tài khoản A hằng ngày. Kiểm quyền hiệu dụng đến Docker/service, thư mục `data/`, cache DVC, hồ sơ cá nhân và Drive; runner chỉ có đường triển khai đã duyệt và artifact cần cho release. Kiểm biên phân quyền kể cả qua Docker. Nếu repo/host không cưỡng chế được, giữ runner ngoại tuyến, dùng script tay dự phòng và ghi CD tự động chưa đạt theo phân loại R2. Không mở port inbound.
- Nghiệm thu: lưu bằng chứng giới hạn workflow/ref/tag và quyền host, thử job PR/branch/tag không đủ điều kiện với fixture không được cấp runner/deploy. Tag đã duyệt chạy đúng SHA. Thử digest sai, bundle hỏng, extractor lệch, hai trigger gần nhau và lần chạy lại. Hoàn nguyên image/bundle/client tương thích, restart, kiểm version/role/inference thực và ghi nếu rollback lỗi. A kiểm chéo script dự phòng và trigger tự động nếu đủ điều kiện bật runner; ghi trạng thái từng đường.

**S22 · A · P1 · 4h · S09, S11  Monitoring**
- A chủ trì, B review cấu hình API/hạ tầng. Đo latency, lỗi, uncertain, frame thiếu, backlog, role/bundle; giới hạn cardinality và không log nội dung phiên. Kiểm scrape/dashboard với tải thật sau S18; lưu ảnh/log từ fixture hoặc số tổng hợp, không gọi đây là drift đã chứng minh.

**S23 · A · P1 · 4h · M3, S18/S19, S21, S22 cho phép đo cuối  Đo hiệu năng**
- Baseline sau M3. Đo lại trên release pin, máy cố định, batch=1/warm-up/≥100 lượt hợp lệ, ghi mẫu số và lỗi. p50/p95 từ đầu nghỉ đến hiện thẻ và compute sau ranh giới, tách decode/extract/wait/normalize/infer/network/UI. Ghi RAM và tải đồng thời app + Compose; timing từ phiên thật, log không chứa keypoint/clip.

### Giai đoạn 3: Hoàn thiện thực nghiệm và kiểm bàn giao (22/12 – 04/01)

**S26 · A · P2 · 2h + máy · S12  Seed 2 và 3 cho cả hai bảng**
- Chạy seed 2 và 3 cho ba mạng trên hai vocab theo cùng ngân sách đã công bố. Khóa checkpoint/threshold validation cho từng run trước khi chấm. SVM ghi rõ tính xác định. S32 ghi số run dự kiến và thực tế, seed/mean/std, phần thiếu giữ thẻ và ghi hướng phát triển.

**S27 · A · P2 · 3h · S16  So sánh nhiều embedding**
- Đánh giá thêm 1–2 embedding trên cùng split truy vấn. Bảng top-1/Recall@5/latency/RAM, revision, preprocess và mẫu số. Model chạy chính vẫn theo D8 đã duyệt.

**S34 · A · P2 · 3h + máy · S06B, S12; có landmark mặt trong cache và protocol đã khóa  Ablation landmark mặt**
- So cấu hình 67 điểm với cấu hình thêm landmark mặt trên cùng mẫu có dữ liệu mặt, split/seed và ngân sách validation. Khóa cách xử lý clip thiếu mặt, ghi số clip/người còn lại, thay đổi RAM/cache/latency. Báo kết quả so sánh riêng. Không đổi model/contract chính hay chọn cấu hình từ test. Nếu extractor đã chọn không có landmark mặt, ghi điều kiện chưa đạt trên thẻ Backlog; việc dùng extractor khác cần quyết định riêng.

**S28 · A 3h + B 2h · P1 · S05  Tập tự quay ranh giới nghỉ (A chủ trì)**
- Dùng Windows Camera, quay có đồng ý và lưu riêng ngoài Git/dữ liệu gốc. B viết script annotation xem clip và ghi timestamp theo vị trí thời gian của video đang trình chiếu (ms kể từ đầu clip) vào CSV; không lấy giờ hệ thống lúc bấm. A khóa val/test theo người hoặc buổi quay, ghi rõ đơn vị split, người gán, clip ID nội bộ và dung sai, trước khi dùng. Bàn giao phần val sớm cho S15, giữ test riêng tới S32.
- Kiểm script bằng clip tổng hợp có mốc biết trước, pause/seek, sửa và export lại không nhân bản mốc. Annotation thật theo ranh giới quan sát; kiểm bất đồng trên một mẫu chung và báo quy tắc/độ lệch. S32 chỉ chấm boundary trên tập này, xuất số tổng hợp. Không đưa video/frame/keypoint người thật vào prompt/log/fixture.

**S29 · B · P1 · 3h · S20, S21  Kiểm `.exe` trên Windows sạch**
- Chạy cả thư mục release trên máy khác/VM đã kiểm không có Python dev và công cụ build, ghi cấu hình; tài khoản mới trên máy dev chỉ là smoke. Kiểm camera thật, file Unicode, tra cứu/player, lỗi quyền camera/network, hủy/timeout và version lệch. Dùng backend local đã chuẩn bị, ghi bằng chứng và checksum. Nếu VM không truy cập webcam, chạy bài camera thật trên máy Windows khác đủ điều kiện; bằng chứng VM chỉ xác nhận các ca đã chạy.

**S35 · A · P1 · 4h · S03, S30, S06A cho lõi, S06B cho phần bổ sung  Chọn bước minh hoạ từ keypoint**
- Chọn một clip tham chiếu mỗi từ trong vocab app khóa tại S03, gắn bộ ảnh với đúng entry/biến thể của clip đó. Chọn signer train/val, decode tốt, tay rõ; kiểm theo bảng gán signer canonical cả khi clip ở all_rows mang `excluded`. Ưu tiên lô lõi sẵn sàng, phủ bổ sung sau S06B. Chọn 3–5 mốc theo vận tốc/đổi hướng và khoảng cách tối thiểu, rồi A xác nhận thứ tự, động tác tĩnh và pha tay nhìn rõ. Dùng cùng clip xuyên suốt một bộ.
- Xuất staging local ở `D:/signora-derived/illustration-refs/`. Bản gửi là khung VieSign thật **giữ nguyên, không che/crop mặt** (biểu cảm miệng, mắt, mũi, lông mày là một phần của ký hiệu), chỉ bỏ metadata nhúng. Hình người que 2D gồm thân, hai tay, ngón tay và **các điểm mặt** (mắt, mũi, miệng; dùng landmark mặt nếu extractor có, không thì điểm mặt của pose). Không xuất landmark số. Manifest local pin entry/biến thể, clip/timestamp, source hash, trạng thái A duyệt và hash của đúng hai ảnh gửi.
- Test fixture tổng hợp: số bước, khoảng cách tối thiểu, clip tĩnh, mất tay; ảnh người que đúng phép đổi toạ độ (không lật). Kiểm signer test/chưa gán bị chặn, khung ngoài danh sách không đủ điều kiện gửi. A xem lại khung trước bàn giao.

**S36 · B · P1 · 6h · spike độc lập bằng fixture; lô thật sau S30/S35  Sinh ảnh bằng Antigravity**
- Tuần 2 dùng hai ảnh fixture tổng hợp để thử đúng phiên bản/tài khoản Antigravity, ghi bản cài, chế độ, model agent và công cụ sinh ảnh nếu hệ thống công bố. Kiểm nhận cả hai ảnh tham chiếu, tạo tệp ảnh đọc được trong artifact, import được vào staging, đo quota/giờ qua log rút gọn. Exit 0 hoặc `SUCCESS` chưa đủ. Thử headless bằng CLI chính thức nếu hỗ trợ; nếu không đạt, dùng Antigravity IDE theo lô nhỏ như người dùng chốt. Không đổi sang API riêng nếu chưa được người dùng quyết.
- Dùng nhân vật mẫu hư cấu cố định. Yêu cầu lấy tư thế từ hai ảnh S35: giữ hình/hướng bàn tay **và biểu cảm khuôn mặt (khẩu hình miệng, mắt, mũi, lông mày)**, vẽ trên nhân vật hư cấu, không vẽ lại diện mạo nhận ra được của người trong khung, biển tên hay bối cảnh. Đối chiếu hash hai ảnh với danh sách A duyệt trước gửi, dùng phiên riêng cho sinh ảnh và chỉ cấp quyền đọc staging đã lọc/ghi thư mục kết quả. Không nhập ảnh người thật bằng workflow code/headless cấp quyền rộng hoặc qua dịch vụ khác.
- Lưu ảnh sinh vào staging ngoài Git theo `entry_id + set_version + step_index + attempt`. Giữ local prompt template/version, hash đầu vào/ra, model và trạng thái job. Chỉ đưa số tổng hợp và mã phiên/lỗi đã lọc vào evidence; không lưu/log bản đính kèm, tool trace có ảnh, frame gốc hoặc số keypoint. Chặn gửi trùng trên resume, đánh dấu retry/failed riêng và không ghi đè ảnh đã duyệt.
- Lô thật đầu tiên tối đa 5 từ sau S30/S35 để đo tỷ lệ sinh đạt, quota, thời gian cả IDE/CLI và thời gian A duyệt. Test resume bằng fixture, ca artifact lỗi và deny input ngoài danh sách. 94–104 từ × 3–5 ảnh là khoảng **282–520 ảnh** trước retry. Sau pilot dự báo số bộ hoàn chỉnh theo giờ/quota thực, chạy/duyệt theo lô nhỏ. Giữ đích P1 cho vocab app, ghi các entry thiếu và ETA; không bật bộ chưa đạt.

**S37 · B · P1 · 5h · S05/S11, schema theo fixture S36; dùng lô thật khi sẵn  Công cụ duyệt và gắn nhãn**
- Công cụ local PySide6 hiển thị ảnh AI, hình người que, frame gốc và player clip 0,5× cho người duyệt. PostgreSQL quản lý theo entry/biến thể, set_version, step_index, hash ảnh, trạng thái, mô tả, người duyệt, ngày duyệt và số bước dự kiến. Migration lên/xuống/lên kiểm bằng PostgreSQL thật. Chỉ lưu hồ sơ nội bộ ngoài Git; snapshot phục vụ không chứa ảnh tham chiếu, ID signer hay prompt.
- Trạng thái từng ảnh: chờ duyệt/đạt/sai/sinh lại. Retry tạo phiên bản mới ở staging, giữ lịch sử và mô tả cũ để đối chiếu, không tự kế thừa phê duyệt. Test đổi trạng thái, ảnh thiếu/sai hash, sai thứ tự, nhiều phiên bản và thu hồi. S38 phát hành/thu hồi nguyên bộ theo phiên bản. API chỉ thấy snapshot hiện hành đã duyệt; rollback không bật lại bộ đã thu hồi.

**S38 · A · P1 · 8h · S37, từng lô đầu ra S36  Duyệt và gắn nhãn ảnh minh hoạ**
- A tự đối chiếu trực tiếp video nguồn theo đúng biến thể. Checklist từng ảnh: đúng hình tay/ngón, hướng tay, trái/phải, vị trí với thân, biểu cảm mặt (khẩu hình miệng, mắt, mũi, lông mày), thứ tự/pha chuyển động và mô tả tiếng Việt. Loại hoặc sinh lại nếu còn nhận ra người thật hay chi tiết định danh, kể cả khi tư thế đúng. Phê duyệt nguyên bộ hoàn chỉnh theo hash, đủ bước và mô tả, không duyệt hình rời để lấp bước thiếu. Tài liệu QIPEDC dùng tham khảo, mức kiểm chứng là nhóm tự đối chiếu.
- Bàn giao snapshot đã duyệt version/hash, báo số bộ đạt/tổng vocab app, số ảnh loại/sinh lại, entry thiếu tham chiếu/thiếu ảnh và thời gian duyệt thực. B đo thao tác bổ trợ, A giữ quyết định duyệt/gắn nhãn. Bộ chưa hoàn chỉnh/mất bước trả về clip theo Q11 nếu còn khả dụng.

**S39 · B · P1 · 4h · S17, contract S05 cho tích hợp fixture; S38 cho snapshot nghiệm thu  Hiển thị minh hoạ từng bước**
- API lookup và URL ảnh local chỉ phục vụ nguyên bộ đúng entry/biến thể đã duyệt trong snapshot đang pin. UI hiện ảnh + mô tả theo thứ tự, nhãn “Ảnh minh hoạ do AI sinh, nhóm đã đối chiếu với video gốc, chưa kiểm chứng chuyên gia” và nút xem clip theo Q11. Bộ thiếu/sai hash hoặc bị thu hồi chuyển về clip hợp lệ hoặc metadata nếu clip vắng. Test discovery/URL trực tiếp của ảnh staging/chưa duyệt/thu hồi, bộ thiếu, sai biến thể, Unicode và thay snapshot/rollback. Client hiển thị offline qua backend local, không gọi Gemini khi demo.

**S40 · B chủ trì, A duyệt · P2 · Backlog, giờ TBD sau pilot · S35–S39  Mở rộng minh hoạ tới danh mục tra cứu**
- Trần catalog metadata là 1.182 lớp, không suy ra có clip tham chiếu train/val đủ điều kiện cho tất cả. Dùng lại đúng cổng S30/S35/S36, A duyệt theo S38, báo độ phủ theo entry/biến thể và lý do thiếu. Ước lượng giờ người/quota theo pilot trước khi kéo khỏi Backlog.

**S32 · A · P1 · 5h + máy · S12–S15, S28, khóa test theo mô hình/seed  Chấm cuối và kiểm chứng kết quả**
- Freeze biên bản pin split/vocab, train/dev lineage, ngân sách và danh sách seed, checkpoint/threshold/model role và cấu hình phân đoạn. S26 hoàn tất các run dự kiến hoặc ghi rõ run còn thiếu trước khi mở số test. Chấm chỉ run đã khóa, không dùng số test để đổi model, threshold hay chọn demo. Giữ app-demo tách biệt. Hai bảng closed-set evaluation chỉ dùng SI447; unknown ngoài SI447 chỉ tham gia vai trò validation/test đã khóa cho phép đo từ chối. Tại cổng freeze, khóa cả danh sách run hiện có và trạng thái seed chưa làm; S26 ở Backlog không chặn nghiệm thu P1. S34 chỉ phân tích validation riêng.
- Xuất hai bảng SI447 (4 phương pháp), unknown theo vocab (AUROC/FAR/coverage/độ đúng phần chấp nhận), app lõi/bổ sung, WER tổng hợp và boundary nghỉ tự quay riêng. Ghi seed, manifest và artifact hashes, mẫu số, clip/signer, lỗi, thời gian/tài nguyên. B review tái lập bằng fixture, kiểm snapshot số liệu và lệnh chấm. Mọi bảng chưa chạy ghi NOT VERIFIED.

**Việc có điều kiện và mở rộng:** B theo dõi trong S31 xem môn có đòi PC self-host. A theo dõi VSL400 đến M3, chỉ tiếp nhận khi được duyệt, điều khoản phù hợp và có cách bảo vệ signer-test xuyên nguồn hoặc protocol thí nghiệm riêng được duyệt. Không chặn VieSign, không đổi evaluation. PC LAN, VSL400, Multi-VSL (chỉ khi đủ dữ liệu/điều khoản), TTS và mobile/web ghi Backlog mở rộng theo v0.7, đưa việc có điều kiện vào lịch nếu điều kiện được xác nhận. Các thẻ P2 S26/S27/S34/S40 nằm trong Backlog, có điều kiện kéo và trạng thái riêng.

### Giai đoạn 4: Đóng băng, báo cáo, kiểm cuối, tập dượt (02/01 – 09/01/2027)

**S24 · A + B · P0 · 5h mỗi người · S31 và bằng chứng từng gói  Báo cáo + hồ sơ + slide (B tổng hợp, A kiểm số)**
- Khung 10 bước ch3 (Business understanding → Feedback) + mục đạo đức AI/quyền riêng tư/quyền video + khai báo AI hỗ trợ code. A viết dữ liệu, mô hình, đánh giá; B viết kiến trúc, app, API, MLOps/CI/CD/monitoring; cùng viết mở đầu, kết luận, hướng phát triển (mọi việc chưa xong + Backlog). Bắt đầu viết nháp từng chương ngay khi phần tương ứng xong (từ tuần 3), không dồn cuối.
- B cập nhật bản sao Action Plan DOCX, WBS XLSX, phụ lục DOCX theo mẫu nếu còn phải nộp; giữ mẫu gốc. A bàn giao data/model cards, lệnh tái lập và báo cáo thực nghiệm; B bàn giao sơ đồ, release/README, hướng dẫn chạy và bằng chứng CI/CD/Ops. Checklist cả hai kiểm MSSV, lớp, mẫu, hạn, nguồn, trạng thái từng đầu ra và video/ảnh được phép. Nháp từ tuần 3, không đợi đủ số cuối.

**S25 · A + B · P0 · 3h mỗi người · cổng cuối theo hồ sơ release  Tích hợp cuối + video dự phòng (B chạy release, A kiểm chứng)**
- Cổng toàn bộ trên SHA/release cuối: lint, typecheck, pytest, API + Postgres/pgvector thật, Compose, parity, smoke `.exe`, deploy/rollback và hai luồng demo. Nếu sửa sau cổng, chạy lại phần liên quan và xác nhận SHA phát hành. Quay video dự phòng 3–5 phút bằng nội dung được phép. Bàn giao kịch bản và diễn tập thất bại/mất mạng; ghi thẻ và trạng thái mọi mục chưa đạt. Kiểm snapshot ảnh đúng release và toàn bộ bước đã duyệt, link clip nguồn local, không lộ ảnh tham chiếu hay ảnh chưa duyệt. Video dự phòng có đầu vào/hình được phép ghi lại.

## 6. Cân bằng khối lượng

| Người | Việc | Tổng giờ người (ước) |
|---|---|---|
| A | S01 3, S30 6, S03 5, S04 4, S06A/B 3+2, S07 5, S08 3, M3 2, S12 9, S13 4, S14 5, S15 6, S22 4, S23 4, S26 2, S27 3, S34 3, S28 3, S35 4, S38 8, S32 5, S24 5, S25 3 | **101** |
| B | S31 2, S02 3, S05 5, S33 4, S09 5, S10 8, S11 4, M3 2, S16 8, S17 5, S18 7, S19 5, S20 4, S21 9, S28 2, S29 3, S36 6, S37 5, S39 4, S24 5, S25 3 | **99** |

Ước lượng m3-r3 cho phần đã định giờ: **101 giờ A / 99 giờ B** (thêm minh hoạ S35–S39: A 12, B 15). S40 Backlog chưa định giờ, không nằm trong hai tổng. Trừ các thẻ P2 đã định giờ S26/S27/S34, tải P0/P1 là **93 giờ A / 99 giờ B**. Q3 đã xác nhận cả hai không có lịch bận. Dùng số đo S01/S06A/S12 và pilot S36/S38 để chốt giờ làm/giờ review/dự phòng theo tuần và lịch dùng laptop A. Không tính giờ máy/quota vào giờ người. 8 giờ duyệt tương ứng khoảng 55–102 giây/ảnh trước retry nếu toàn bộ 282–520 ảnh được chuyển duyệt; không cam kết phủ đủ trước khi đo. Khi quá tải, chuyển harness/hồ sơ/kiểm độc lập theo năng lực và dự báo lại.

Giao chéo: A review S05/S09/S18 (contract/inference) và tập truy vấn S16. B review S03/S08/S15/S32 (split/bundle/segmentation/tái lập). A review release manifest/rollback ở S21. S24/S25 mỗi người kiểm đầu ra của người còn lại.

## 7. Lịch theo tuần

| Tuần | A | B | Mốc cuối tuần |
|---|---|---|---|
| 1: 03/12 – 07/12 | S01, S30, S03, S04, bắt đầu S06A nếu đủ cổng | S31, S02 local, S05, S11 tracking, S33 | Contract lõi mục tiêu 05/12, smoke onedir, audit và dự báo trích điểm; push đã duyệt, xác nhận CI theo SHA |
| 2: 08/12 – 14/12 | S06A/B, S07, S08, M3, S28-val và khởi động S15/S12 theo tài nguyên | S09, S10, S11 ghép API, M3, S28 (B), mở S16 với fixture, spike S36 bằng fixture tổng hợp | **M3 mục tiêu 12/12, chậm nhất 14/12**, SVM thật với client đóng gói. Có ETA cache/train sau số đo |
| 3: 15/12 – 21/12 | S12, S13, S15, S35, S22 khung, nháp S24 | S16, S17, S18 replay, S36 lô thử sau duyệt nguồn, S37/S39 fixture, S21 pipeline thử, nháp S24 | Tra cứu chạy trong app theo quyền clip; validation hai vocab và parity fixture, có lịch seed/test và dự báo ảnh sau pilot |
| 4: 22/12 – 30/12 | S14, S28 hoàn tất, S38 duyệt cuốn chiếu theo lô, S22/S23 và S32 theo cổng freeze. S26/S27/S34 nếu kéo từ Backlog và còn tài nguyên | S18/S19, S36 các lô còn lại, S37/S39 tích hợp snapshot, S20, S21, S29 khi có release | Chuỗi + WS, release/rollback có log, catalog minh hoạ theo snapshot, bảng test theo run đã khóa, nháp hồ sơ |
| Dự phòng 31/12 – 01/01 | Re-run đã lên lịch, sửa blocker, bàn giao bằng chứng | Rebuild/rollback, sửa blocker, bàn giao bằng chứng | Dùng khi cần theo Q3, tiếp tục làm trước khi đóng băng 04/01 |
| 5: 02/01 – 04/01 | S32/S23 phần cuối, S24, sửa lỗi và review SHA | S29/integration còn lại, S24, sửa lỗi và review SHA | Nghiệm thu trên bản release, **đóng băng tính năng 20:00 04/01** |
| 6: 05/01 – 08/01 | S25, S24 hoàn thiện, tập dượt | S25, S24 hoàn thiện, tập dượt | Cổng kiểm cuối 05/01; video dự phòng 06/01; tập dượt 07–08/01 |
| 09/01 (Th7) | Bảo vệ | Bảo vệ | Demo |

Các chuỗi chặn bàn giao:

- Một từ: S01/S02 local → S05/S33/S04 và S30/S03 → S06A → S07/S08. S11 chạy tracking ở A trước S07/S08. S05 → S09/S10 song song, S11 ghép API sau S09. S06B chạy ngoài đường M3 khi lịch máy cho phép.
- Nghiên cứu: S06B → S12 → S13/S14 → S32. S28-val cùng S07 → khóa S15 → S32. S26/S34 theo Backlog, khóa danh sách run dự kiến và ghi run còn thiếu trước mở test; P2 không chặn P1.
- Sản phẩm: S15/S09 → S18 → S19. S05/S11 → S16 → S17; clip VieSign ở S16 theo danh mục S30. Minh hoạ: S36 spike độc lập. S03/S30 + S06A/B → S35 → S36 lô thật → S38 (S37 chạy trước bằng fixture) → snapshot. S39 phát triển song song bằng fixture sau S17, nghiệm thu với snapshot S38. S17/S19/S39 → S20 release, cùng S14 và snapshot đã duyệt nếu có → S21 → S29/S23 → S25. S21 chạy fixture sớm. Tính năng tra cứu cơ sở và build thử chạy khi danh mục minh hoạ còn trống; phần minh hoạ chưa nghiệm thu vẫn là thẻ P1, ghi số bộ đạt/việc còn thiếu.

Nếu M3 trễ hoặc số đo vượt khả năng, ghi nguyên nhân/ETA, ưu tiên gỡ blocker, chia lại người và lịch máy. Giữ các thẻ P0/P1/P2. Sau hạn, việc chưa xong vào hướng phát triển kèm trạng thái và bằng chứng đã có.

## 8. Quy trình làm việc

- Theo `CLAUDE.md`: người dùng duyệt plan trước code, mỗi task worktree từ `develop`, Codex code (`gpt-6.1-sol`, medium; thay agy từ 04/12/2026) theo TDD, Codex review, Opus xác minh. Tối đa 3 vòng mỗi giai đoạn; merge `develop` mới nhất vào nhánh task, review toàn nhánh và lưu SHA/lệnh/exit code. Tuần 5 rà release tích hợp, tuần 6 cổng cuối trên SHA phát hành.
- Không chạy trích keypoint/train song song với agent code hoặc Codex trên laptop A (GPU 8 GB, RAM). Lịch chạy máy nặng: ban đêm.
- B kiểm dev/CI bằng fixture tổng hợp và nhận bundle theo S08/D11. Q2 cho phép A chép một số clip VieSign vào thư mục riêng ngoài Git trên máy B. Smoke thủ công được phép có thể trích điểm trong bộ nhớ; keypoint người thật không được bàn giao, lưu trong fixture, log hoặc upload. A chạy nghiệm thu thực trên dữ liệu được phép và chia sẻ kết quả tổng hợp. Ngoại lệ mục 0.3 chỉ cho ảnh 2D đã lọc ở S36; B không nhận file keypoint số/caches người thật.
- Đồng bộ: cập nhật Trello mỗi tối; họp ngắn 15 phút thứ Hai và thứ Năm (xem tiến độ theo bảng mục 7, chuyển việc nếu lệch).
- Commit: tác giả là người làm phần đó (A từ máy A, B từ máy B), conventional commit tiếng Việt, không ghi công AI.

## 9. Rủi ro chính

| Rủi ro | Xử lý |
|---|---|
| Môi trường/đóng gói không tương thích | S01/S33 thử Python/wheel stable, GPU bằng phép tính và train smoke, client onedir trên Windows sạch. Ghi blocker và đo phương án kế tiếp trước khi chốt. |
| Trích điểm hoặc train vượt lịch máy | S06A đo ≥50 clip và S12 đo train; làm lõi M3 trước, chỉ trích clip theo manifest, dự trù re-run và giữ lịch tải nặng tách agent. |
| Độ chính xác thấp (ít mẫu/lớp) | Báo trung thực; demo bằng lớp có nhiều mẫu nhất của từ vựng app, không chọn theo điểm test |
| Camera thật lệch phân bố dữ liệu (góc, ánh sáng) | M3 phát hiện sớm; chuẩn hoá vai; hướng dẫn tư thế khi demo |
| WS/segmentation chưa ổn | Duy trì cổng một từ đã qua kiểm, theo dõi tiếp các thẻ WS/chuỗi; đến hạn ghi hạng mục chưa đạt vào hướng phát triển. |
| `.exe` lỗi đóng gói MediaPipe | Phát hiện ở S33 và xử lý trước M3. Nếu đến bảo vệ vẫn lỗi, ghi trạng thái thực và chạy đường fallback đã diễn tập; source smoke không tính là nghiệm thu `.exe`. |
| Hai người lệch tiến độ | So capacity/giờ người/giờ máy và bằng chứng từng tuần. Chuyển việc độc lập trước khi một đường găng thiếu người kiểm. |
| Quyền phát hoặc CD local chưa rõ | Q11-a: phát clip VieSign chỉ trong demo local học tập, ghi công, ghi quyền chưa xác minh từng clip; báo cáo nêu giới hạn. S31 xác nhận yêu cầu học phần và CD local. |
| Ảnh minh hoạ sai động tác/biểu cảm hoặc nhận diện được người thật | Khung gửi giữ nguyên mặt để không mất biểu cảm (người dùng chốt); prompt yêu cầu nhân vật hư cấu; S38 kiểm cả tay và biểu cảm, loại ảnh sai hoặc giống người thật, duyệt theo bộ. S39 chỉ phục vụ snapshot đã pin, ghi nguồn, giới hạn kiểm chứng và phần chưa phủ trong báo cáo. |
| Headless không sinh ảnh hoặc hết hạn mức | S36 thử fixture tuần 2, dùng Antigravity IDE nếu CLI không đạt, dự báo theo pilot. Từ chưa có ảnh đạt tiếp tục tra cứu/clip local theo Q11, ghi minh hoạ chưa hoàn thành. |
| Runner có quyền rộng hoặc không hạn chế được workflow | A/B xác minh dispatch và quyền hiệu dụng ở S21 trước khi đăng ký/bật; nếu thiếu biên cách ly giữ runner ngoại tuyến và nghiệm thu script dự phòng, báo trạng thái CD tự động. |

## 10. Quyết định đã chốt

Đã trả lời (ticket): Q1 94 lớp + app 94 lõi và từ bổ sung; Q2 được chép clip sang B; Q3 không có lịch bận; Q4 giao Opus chọn → self-hosted runner (D12); Q5 được nối remote/push; Q6 mã thẻ `SN-XXX` từ 001, P2 lên Backlog. Opus quyết Q7 (D3), Q8 (D7), Q9 (D11), Q10 (S28); người dùng có thể bác.

Mã thẻ: khi tách Trello, mỗi ID S.. đổi sang `SN-XXX` theo thứ tự thực hiện (bảng ánh xạ ghi ở bản plan cuối). Nhãn Trello đặt tên P0/P1/P2; người làm ghi trong mô tả thẻ, thẻ của B để trống thành viên.

- **Q11 (đã chốt = a):** phát mọi clip VieSign hợp lệ trong demo local học tập, ghi công bộ dữ liệu và nguồn, ghi rõ quyền từng clip chưa xác minh, không phân phối.
- **Minh hoạ chữ → ký hiệu (đã chốt 03/12):** ảnh từng bước do AI sinh qua **Antigravity (Gemini)**, tham chiếu hình người que từ keypoint và khung VieSign thật giữ nguyên mặt vì biểu cảm là một phần ký hiệu (ngoại lệ dữ liệu mục 0.3), người dùng tự duyệt và gắn nhãn (S35–S39).

## 11. Ánh xạ mã thẻ Trello

Thứ tự theo lịch thực hiện. Tên thẻ `[SN-XXX] <tên việc>`; nhãn P0/P1/P2; người chủ trì ghi trong mô tả (A = An, B = Dương), thẻ B để trống thành viên. Nhánh `feat/sn-xxx-<tên-ngắn>`, bằng chứng `plan/sn-xxx-evidence/`.

| Mã thẻ | ID plan | Chủ trì | Cột |
|---|---|---|---|
| SN-001 | S01 | A | Todo |
| SN-002 | S31 | B | Todo |
| SN-003 | S30 | A | Todo |
| SN-004 | S02 | B | Todo |
| SN-005 | S03 | A | Todo |
| SN-006 | S04 | A | Todo |
| SN-007 | S05 | B | Todo |
| SN-008 | S06A | A | Todo |
| SN-009 | S06B | A | Todo |
| SN-010 | S33 | B | Todo |
| SN-011 | S07 | A | Todo |
| SN-012 | S08 | A | Todo |
| SN-013 | S09 | B | Todo |
| SN-014 | S10 | B | Todo |
| SN-015 | S11 | B | Todo |
| SN-016 | M3 | A + B | Todo |
| SN-017 | S12 | A | Todo |
| SN-018 | S13 | A | Todo |
| SN-019 | S14 | A | Todo |
| SN-020 | S15 | A | Todo |
| SN-021 | S16 | B | Todo |
| SN-022 | S17 | B | Todo |
| SN-023 | S18 | B | Todo |
| SN-024 | S19 | B | Todo |
| SN-025 | S20 | B | Todo |
| SN-026 | S21 | B | Todo |
| SN-027 | S22 | A | Todo |
| SN-028 | S23 | A | Todo |
| SN-029 | S28 | A + B | Todo |
| SN-030 | S29 | B | Todo |
| SN-031 | S35 | A | Todo |
| SN-032 | S36 | B | Todo |
| SN-033 | S37 | B | Todo |
| SN-034 | S38 | A | Todo |
| SN-035 | S39 | B | Todo |
| SN-036 | S32 | A | Todo |
| SN-037 | S24 | A + B | Todo |
| SN-038 | S25 | A + B | Todo |
| SN-039 | S26 | A | Backlog |
| SN-040 | S27 | A | Backlog |
| SN-041 | S34 | A | Backlog |
| SN-042 | S40 | B | Backlog |
