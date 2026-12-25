# Báo cáo audit VieSign-10K (SN-003)

Ngày chạy: 10/12/2026 · Chủ trì: An (A) · Bàn giao: SN-005, SN-008, SN-009 (cổng SI447), SN-021 (quyền và metadata), SN-032 (minh hoạ).

Mọi số liệu dưới đây đo trên kho cục bộ bằng `ml.audit.viesign`, kèm mẫu số. Phần chưa kiểm ghi **NOT VERIFIED**. Báo cáo không chứa frame, ảnh hay keypoint người thật.

## 1. Nguồn, phiên bản và lệnh tái lập

- Nguồn: VieSign-10K (Zenodo record 23610105), thư mục `data/VieSign10K/VieSign10K/`. `README_447.md` công bố 10.515 video, 3.659 lớp. Video gốc lấy từ YouTube và QIPEDC.
- SHA-256 của tệp metadata lúc chạy:

| Tệp | Kích thước (byte) | SHA-256 |
|---|---:|---|
| `ISLR_447_all_rows.csv` | 313.402 | `8fbabf52…f9a20` |
| `ISLR_447classes_4252videos.csv` | 143.092 | `ec7e5e4c…95006` |
| `class_split_audit.csv` | 48.766 | `ed2146fd…e4f` |
| `signer_assignment.csv` | 940 | `3ff44f5a…19fb` |
| `split_summary.json` | 1.250 | `94f7a1a9…a4f1f4` |
| `validation_checks.csv` | 158 | `c9b1fe2a…e730` |

  Bản đầy đủ nằm ở `derived/sn-003/run.json`, trường `sources`.
- Môi trường: Python 3.12.16, OpenCV 5.1.0, backend FFMPEG. Profile `dev+app` đặt ở `D:/signora-smoke/sn003-audit` (`uv sync --locked --no-default-groups --group dev --group app`). Chạy từ gốc repo:

```powershell
& 'D:\signora-smoke\sn003-audit\Scripts\python.exe' -m ml.audit.viesign 'inventory' '--data-root' '<workspace>\data\VieSign10K\VieSign10K' '--out' '<workspace>\derived\sn-003'
& 'D:\signora-smoke\sn003-audit\Scripts\python.exe' -m ml.audit.viesign 'analyze' '--out' '<workspace>\derived\sn-003'
& 'D:\signora-smoke\sn003-audit\Scripts\python.exe' -m ml.audit.viesign 'sample' '--out' '<workspace>\derived\sn-003' '--checklist' '<workspace>\plan\sn-003-evidence\manual-review.md' '--seed' '20261204'
```

- Thời gian: tiến trình `inventory` bắt đầu 09:36:31 (+07); `run.json` ghi `started` 09:36:44,8 và `finished` 10:01:13,2 (+07), khoảng 24,5 phút cho 10.553 tệp, tổng 6.250.707.661 byte (6,25 GB). `analyze` đo bằng `time`: 13,6 s.
- Phiên bản mã: `inventory` chạy trên nhánh `feat/sn-003-viesign-audit` (gốc `develop` `0c8dab4`, mã audit lúc đó chưa commit). Digest từng module ở `derived/sn-003-logs/code-digest.txt`. Sau đó sửa lỗi đối chiếu `class_split_audit` (mục 7) và chạy lại `analyze`. Bản sửa chỉ đụng `analysis.py`, không ảnh hưởng phép đo của `inventory`. SHA commit cuối ghi trong comment Trello của SN-003.
- Bảo toàn nguồn: snapshot trước và sau (`derived/sn-003-snapshot/`) khớp hoàn toàn. Cả 10.560 tệp khớp tên, kích thước và mtime; 57 SHA-256 mẫu (50 video theo seed 20261204 và 7 tệp metadata) cũng khớp. Công cụ từ chối ghi vào `data/`, vào `--data-root` và vào mọi thư mục thuộc repo hay worktree git.

## 2. Kiểm kê tệp

| Chỉ số | Số | Mẫu số |
|---|---:|---|
| Tệp video | 10.553 | toàn bộ `video_raw/` |
| MP4 / WebM | 6.344 / 4.209 | 10.553 |
| Tiền tố A / B / D / T / VTV / W / Y | 890 / 915 / 745 / 226 / 3.608 / 3.464 / 705 | 10.553 |
| Hậu tố B / N / T / không có | 522 / 530 / 500 / 9.001 | 10.553 |
| Có SHA-256, không lỗi đọc | 10.553 | 10.553 |
| Stem trùng nhau, ID rỗng hoặc trùng, ghép mơ hồ | 0 | 10.553 |
| Codec h264 / VP8 / VP9 | 6.118 / 4.209 / 226 | 10.553; mọi WebM là VP8; 226 VP9 đều là MP4 3840×2160 (tiền tố T) |
| Độ phân giải phổ biến: 1280×720 / 3840×2160 | 4.209 / 226 | 10.553 |
| fps: 30 / 25 / 24 / 60 / 27 (làm tròn) | 6.344 / 3.807 / 396 / 4 / 2 | 10.553; khoảng 23,98–59,94, không clip nào nằm ngoài 10–60 |
| Thời lượng ước lượng: nhỏ nhất / trung vị / lớn nhất | 0,2 s / 3,37 s / 17,48 s | 10.553 |
| Lệch thời lượng so với CSV > 0,25 s | 0 | 7.664 clip có dòng CSV |

## 3. Decode và hướng ảnh

- Mở được và đọc được frame: 10.553/10.553. Không có lỗi mở, không có clip 0 frame, không có lỗi đọc.
- `expected_stop` (số frame đọc được bằng số frame trong metadata): 6.254.
- `unverified_stop`: 4.299 clip (4.195 WebM, 104 MP4). Ở các clip này số frame đọc được ít hơn metadata 1 frame (4.292 clip) hoặc 2 frame (7 clip). Không clip nào thiếu số frame metadata hay có báo lỗi. Đây là cách FFmpeg ước lượng số frame từ thời lượng container.
  - **Quyết định người dùng (10/12/2026):** chấp nhận lệch ≤ 2 frame và phân loại là "đọc đến cuối, số frame metadata là ước lượng", không tính là lỗi decode.
  - Trong SI447 có 566 clip thuộc nhóm này: train 215, val 267, test 84.
- Hướng ảnh: backend không trả metadata hướng, nên cả 10.553 clip ghi `unknown`. Tự xoay của backend ở trạng thái tắt cho cả 10.553 clip, nên frame đọc ra không bị xoay. Hướng thực tế do An quan sát trong checklist xem tay (**NOT VERIFIED** cho tới khi điền).

## 4. Nhãn, tệp và ID

- `ISLR_447_all_rows.csv`: 7.664 ID, đều có tệp. SI447 (`ISLR_447classes_4252videos.csv`): 4.252 ID, đều có tệp. Không có ID trong CSV mà thiếu tệp (`missing_video_ids` rỗng).
- Tệp chưa có nhãn (không có dòng trong `all_rows`): **2.889** tệp, gồm W 2.024, D 369, Y 286, T 123, VTV 80, B 4, A 3. Các tệp này giữ trạng thái chưa nhãn, signer chưa biết, và **bị loại khỏi mọi luồng học hay chọn tham số**.
- Đọc cột split: SI447 dùng cột `split` của tệp 4.252 dòng; `all_rows` dùng cột `split_signer_independent`. Cột `split` của `all_rows` (split 1182 cũ) chỉ được ghi lại để tham khảo. Hai CSV khớp nhau theo ID ở cả `split`, `Meaning` và `Signer`.
- Dòng `excluded`: **3.412** dòng, chia theo signer partition: train 1.890, val 949, test 513, chưa gán 60.
- Chênh lệch so với số công bố: 10.553 tệp so với 10.515 video trong README, dư **38**. Không có danh mục 10.515 ID để đối chiếu, nên **chưa giải thích được** phần dư này. Số chưa nhãn (2.889) và số nhóm trùng byte (364) không dùng để quy nguyên nhân. Không tệp nào bị bỏ.

## 5. Trùng byte và dấu hiệu trùng nguồn

**Trùng byte (SHA-256):** 364 nhóm, mỗi nhóm đúng 2 tệp, tổng 728 tệp. Đa số là các biến thể hậu tố B/N/T của cùng một ID gốc.

| Hai tệp trong cặp thuộc partition | Số cặp |
|---|---:|
| excluded – excluded | 280 |
| train – train (SI447) | 35 |
| val – val (SI447) | 20 |
| chưa nhãn – chưa nhãn | 21 |
| test – test (SI447) | 5 (10/887 clip test) |
| excluded – train | 1 |
| chưa nhãn – val | 1 |
| excluded – chưa nhãn | 1 |

- **Không có cặp trùng byte nào nối một tệp của signer test với tệp thuộc signer khác.**
- 3 cặp giống hệt byte, cả hai phía có nhãn nhưng khác `Meaning` (**xung đột nhãn**):
  - `B0912`/`B0913`: val – val, nằm trong SI447.
  - `VTV0371`/`VTV0372`: excluded – train.
  - `W00032B`/`W01294B`: excluded – excluded.
- 2 cặp giống hệt byte chỉ có nhãn ở một phía (**thiếu nhãn**, không phải xung đột): `W00150`/`W01393` (chưa nhãn – val), `W03134B`/`W03645B` (excluded – chưa nhãn).
- Danh sách đủ 364 cặp: `derived/sn-003/summary.json` trường `byte_duplicate_groups` và các dòng `link_type=byte` của `derived/sn-003/suspects.csv`.
- **Quyết định người dùng (10/12/2026):** giữ nguyên benchmark như VieSign công bố. Các cặp trùng trong cùng split (35 train, 20 val, 5 test) và cặp xung đột nhãn `B0912`/`B0913` bàn giao cho SN-005 quyết định có khử trùng hay không. Cổng ghi các cặp này là "đã biết", không chặn.

**Trùng hình (dHash):** lấy 3 dHash 64 bit ở các mốc 25/50/75%. Một cặp là ứng viên khi Hamming ≤ 6 ở cả ba mốc và thời lượng chênh ≤ 0,5 s (so theo mili giây nguyên).
- So đủ chữ ký: 10.518/10.553 tệp đủ điều kiện, 3.158.721 cặp thực so, **701.417** cặp ứng viên.
- So một phần: 35 tệp chữ ký ít biến thiên được so với tệp signer test theo các mốc còn dùng được: 18.678 cặp thực so, 732 ứng viên. Tổng ứng viên trong `suspects.csv`: 702.149 dòng dHash (cộng 364 dòng byte = 702.513 dòng).
- Trong 701.417 ứng viên so đủ, 58.029 cặp có cùng signer ID. Phân bố khoảng cách lớn nhất trên 702.149 ứng viên: 0 → 428, 1 → 688, 2 → 5.811, 3 → 29.328, 4 → 94.249, 5 → 212.991, 6 → 358.654.
- **Kết luận:** với kho này dHash gần như không phân biệt được video, do cùng phông nền và cùng khung hình. Vì vậy ứng viên dHash chỉ là gợi ý để xem tay, không phải bằng chứng cùng nguồn.
- Cặp giữa signer test và partition khác: 48.394 cặp (47.662 so đủ + 732 so một phần; theo partition: test–chưa nhãn 26.773, test–val 11.778, test–train 9.843). Không cặp nào có khoảng cách 0 ở cả ba mốc. Chỉ 15 cặp có cùng `Meaning`.
- Giới hạn: không phát hiện được các biến thể crop, xoay, lật gương, cắt đoạn, đổi tốc độ hay lệch mốc.

## 6. Cổng SI447 / D5 / D6 (SN-005, SN-008, SN-009)

Baseline đo được khớp toàn bộ mốc tham chiếu (`reference_mismatches` rỗng):

| Hạng mục | Đo được | Tham chiếu |
|---|---|---|
| Clip train / val / test | 2.344 / 1.021 / 887 | 2.344 / 1.021 / 887 |
| Signer train / val / test | 25 / 13 / 12 | 25 / 13 / 12 |
| Giao signer train–val, train–test, val–test | 0 / 0 / 0 | 0 |
| Lớp có mặt ở cả 3 split | 447 | 447 |
| Lớp D5 (≥6 train / ≥2 val / ≥2 test) | 94 | 94 |
| `validation_checks.csv` và `class_split_audit.csv` | khớp, 0 sai lệch; đã kiểm 1.182/1.182 lớp, tập lớp khớp hai chiều với `all_rows`, không dòng lặp | — |

- **Tác động theo từng phép lọc** (mẫu số 2.344/1.021/887 clip, 94 lớp D5):

| Kịch bản | train / val / test | Lớp D5 |
|---|---|---:|
| Baseline công bố | 2.344 / 1.021 / 887 | 94 |
| Quyết định 1 (đếm cả lệch ≤ 2 frame là đạt) | 2.344 / 1.021 / 887 | 94 |
| Chỉ tính `expected_stop` | 2.129 / 754 / 803 | 62 |
| `expected_stop` và loại mọi tệp nằm trong cặp dHash với signer test (cách đếm `impact` của công cụ) | 2.128 / 753 / 665 | 48 |
| Quyết định 1 và loại mọi tệp nằm trong cặp dHash với signer test | 2.184 / 793 / 666 | 55 |

  Hai dòng cuối chỉ để tham khảo: công cụ coi 3.802 tệp là "dính liên kết" vì nằm trong ít nhất một cặp dHash với signer test (609 trong SI447: train 160, val 228, test 221). Do dHash không đặc hiệu (mục 5), quyết định 3 không dùng kịch bản này; benchmark giữ nguyên trừ khi An xác nhận cặp cùng nguồn.
- **Lý do công cụ để `gate = pending_decision`:** (1) 4.299 clip `unverified_stop` (đã xử lý bằng quyết định 1); (2) 3.802 tệp dính cặp dHash với signer test, chưa xem; (3) xác minh signer test chưa đủ (`test_signer_verification = incomplete`): 34 tệp đối tác có chữ ký ít biến thiên, trong đó có 2 tệp test `VTV0586`, `VTV1468` chưa so đủ. Mục (2) và (3) được xử lý thủ công theo quyết định 3.
- **Rò rỉ signer test:**
  - Theo ID, signer test tách rời với các split khác (giao = 0).
  - Theo byte, không có cặp nào nối signer test với signer khác hay chưa biết.
  - Theo dHash: **quyết định người dùng (10/12/2026)** cho phép mở cổng có điều kiện. Điều kiện: An xem tay 15 cặp test – signer khác có cùng `Meaning` và 17 cặp test – chưa nhãn có khoảng cách ≤ 1 (tổng 32 cặp); ngoài ra xem bổ sung 2 tệp test chữ ký chưa đủ. Danh sách: `plan/sn-003-evidence/manual-review-pairs.md`. Phần trùng hình còn lại ghi **NOT VERIFIED** (giới hạn heuristic).
- **TRẠNG THÁI CỔNG: MỞ (An duyệt 25/12/2026, `manifests/GATE_OPEN.json`).** An đã xem đủ 32/32 cặp, 2/2 tệp test và 28/28 clip đại diện (mục 8).
  - 31 cặp "khác nguồn". Một cặp "cùng nguồn": `VTV2168` (test, người 5) và `VTV2172` (val, người 6), cùng nhãn `phi_công`.
  - **Quyết định của An:** bỏ `VTV2172` khỏi validation, giữ nguyên test. SI447-val còn 1.020 clip; train và test không đổi. Chốt chặn từ chối clip này ở mọi đường học và chọn tham số.
  - Chữ ký gắn với hash manifest: đổi manifest thì phải duyệt lại.
- Bất biến (không phụ thuộc cổng): mọi video của signer test, gồm 513 dòng `excluded`, và mọi tệp chưa biết signer bị loại khỏi train, pretrain, fitting chuẩn hoá, calibration, chọn checkpoint và chọn ngưỡng ở cả `evaluation` lẫn `app_demo`.
- **D6 (ứng viên `excluded`, bàn giao SN-005 chốt vocab):** mẫu số là dòng `excluded` có signer train (1.890) hoặc val (949).
  - Đạt kỹ thuật theo công cụ (chỉ `expected_stop`): train 1.441, val 179. Theo quyết định 1: train 1.890, val 949.
  - Ứng viên sau khi công cụ loại tệp dính cặp dHash với signer test: train 1.438, val 178 (công cụ); train 1.520, val 304 (quyết định 1). Đây là số ứng viên tham khảo, chưa phải danh sách được phép học; SN-005 chốt.
  - Dòng `excluded` có signer test (513) hoặc chưa gán signer (60) không phải ứng viên học.
  - Bảng theo nhãn × signer partition: `derived/sn-003/summary.json`, trường `d6_stages`.

## 7. Lỗi công cụ phát hiện khi chạy thật

Lượt `analyze` đầu báo 1.470 sai lệch `class_split_audit` (735 lớp không giữ lại × 2 trường). Đối chiếu nguồn cho thấy `videos` và `signers` của tệp này được đếm trên toàn bộ `all_rows` (khớp 1.182/1.182 lớp), còn `train/val/test` đếm trên SI447. Công cụ đã đếm nhầm `videos`/`signers` chỉ trên SI447. Đã sửa theo TDD (test đỏ rồi xanh) và chạy lại `analyze`: còn 0 sai lệch.

Sau review toàn nhánh, công cụ được bổ sung: (1) trước khi công bố inventory, hash lại tệp metadata và liệt kê lại `video_raw/`; nếu đổi thì `consistent=false` và cổng chờ (lượt chạy này `consistent=true`, snapshot trước/sau khớp); (2) đối chiếu `class_split_audit` kiểm tập lớp hai chiều và dòng lặp; (3) checklist tách lý do `decode_error` (lỗi thật) khỏi `unverified_stop`. `analyze` và `sample` được chạy lại sau các sửa này; phép đo `inventory` không đổi.

## 8. Xem tay (An)

- Checklist `plan/sn-003-evidence/manual-review.md` do `sample` sinh với seed 20261204 (sinh lại sau khi sửa nhãn lý do; bản cũ chưa điền lưu ở `derived/sn-003-logs/`). Gồm 28 clip: 14 MP4 và 14 WebM, 25 lớp, 14 signer, đủ ba split, có clip thuộc nhóm 10 dài nhất (thời lượng có căn cứ), biến thể B/N/T, tệp chưa nhãn và cặp dính signer test. Không có ngoại lệ fps/thời lượng và không có lỗi decode thật để chọn mẫu.
- Danh sách cặp cần xem: `plan/sn-003-evidence/manual-review-pairs.md` (32 cặp và 2 tệp).
- **Kết quả (An, 25/12/2026):** 28/28 clip đại diện và 2/2 tệp test "ổn"; 31/32 cặp "khác nguồn", 1 cặp "cùng nguồn". Không có mục "không chắc". Bản ghi: `plan/sn-003-evidence/manual-review-results.csv`. Kết luận chỉ ở mức nhóm tự đối chiếu, không xác nhận danh tính hay nhãn ngôn ngữ.
- **Đối chiếu bằng điểm mốc:** so quỹ đạo đầu và tay của 9.874 cặp cùng nhãn giữa signer test và signer train/val. Điểm 0 là giống hệt. Mốc đối chứng là các cặp cùng người, cùng nhãn: 391 cặp có điểm dưới 0,1 và kho có 317 cặp trùng byte. Không cặp test nào dưới 0,15, nên không thấy thêm trường hợp cùng lần quay. Phép này không soi được clip có tay bị che gần hết.
- Cặp `VTV2168`/`VTV2172` có điểm 0,339, tức là phép đo **không** ủng hộ kết luận cùng lần quay. An đã được báo và giữ kết luận, nên clip bị bỏ theo hướng thận trọng.
- **Giới hạn:** nếu hai clip đúng là một lần quay thì mã người 5 (test) và 6 (val) có thể là cùng một người. Người 6 còn 442 clip val dùng để chọn tham số, và 5 clip `nhà` trong app-train. Chưa có căn cứ để gộp hai mã.

## 9. Quyền phát và attribution (Q11, Q2; bàn giao SN-021)

- **Q11 = (a):** mọi clip VieSign hợp lệ (decode được, có nhãn) được phát trong demo local học tập.
  - Theo audit: 7.664 clip có nhãn, tất cả decode được (theo quyết định 1).
  - `rights_status = "chưa xác minh từng clip, chỉ demo học tập local"`.
  - Ghi công: "VieSign-10K (Zenodo record 23610105); nguồn video gốc: YouTube và QIPEDC".
  - Không phân phối, không đóng gói video vào `.exe`, image hay release.
- Nguồn từng clip: metadata công bố không có ID hay URL nguồn theo clip, nên ghi "chưa xác minh nguồn từng clip". SN-021 tra theo `video_id`/SHA-256 trong `manifests/viesign/inventory.csv`.
- **Q2:** đã duyệt chép clip sang máy B vào thư mục riêng, ngoài Git. Không tải lại dữ liệu.
- Dương kiểm quyền phát và metadata bàn giao: **NOT VERIFIED**.

## 10. Điều kiện gửi khung VieSign tới Antigravity (SN-032)

- Quyền phát local theo Q11/Q2 **không** là căn cứ để gửi ảnh cho Google.
- Trạng thái hiện tại: **minh hoạ chưa đủ điều kiện**. An chưa ghi căn cứ theo lô gồm: điều khoản nguồn, việc gửi cho bên thứ ba, cài đặt sử dụng dữ liệu và lưu hội thoại của tài khoản Antigravity thực tế, ngày kiểm.
- SN-003 không gửi ảnh. Trước khi bật SN-032 với ảnh thật, An bổ sung bảng theo lô (lô, ngày kiểm, căn cứ, kết luận), không lưu thông tin đăng nhập.

## 11. Dữ liệu dẫn xuất và bàn giao

- Trong Git: `manifests/viesign/inventory.csv` (10.553 dòng). Cột theo danh sách cho phép: tên tệp, ID, đuôi, kích thước, SHA-256, trạng thái decode, fps, số frame, độ phân giải, thời lượng, hướng, backend, codec, nhãn/signer/split từ CSV công bố, trạng thái metadata, cờ nghi vấn. Không có dHash, điểm frame hay đường dẫn máy. SHA-256 của tệp: `02feae4f…5740`.
- Ngoài Git, ở `derived/sn-003/`: inventory đầy đủ (gồm dHash), `summary.json`, `suspects.csv` (702.513 dòng), checkpoint, `run.json`. Snapshot ở `derived/sn-003-snapshot/`, log ở `derived/sn-003-logs/`. SN-005 đưa vào DVC theo D11, tránh track kép cùng đường dẫn.
