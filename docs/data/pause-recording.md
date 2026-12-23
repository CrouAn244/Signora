# Quay và gán mốc nghỉ (SN-029)

Mục đích: đo xem bộ phân đoạn có tìm đúng chỗ bắt đầu và kết thúc từng động tác. Không cần biết ngôn ngữ ký hiệu; tập này không dùng để dạy hay chấm nhãn từ.

## Quay

1. Mở **Windows Camera**, chọn 720p hoặc 1080p, 30 fps. Ngồi hoặc đứng sao cho thấy cả hai vai, hai khuỷu và hai tay khi hạ xuống; đủ sáng, nền không có người khác.
2. Mỗi người quay **ít nhất 2 buổi** (khác lúc, khác áo hoặc khác chỗ). Một buổi dành cho `val`, buổi kia cho `test`. Một buổi không được chia cho cả hai.
3. Mỗi buổi 6 clip, mỗi clip 30–60 giây:

| Clip | Nội dung |
|---|---|
| 1, 2 | 6–8 động tác, giữa các động tác hạ tay nghỉ khoảng 1 giây |
| 3 | 6–8 động tác, nghỉ bằng cách **giữ yên tay trên không** khoảng 1 giây |
| 4 | Lặp cùng một động tác 5 lần, có nghỉ ở giữa |
| 5 | Động tác có chỗ giữ yên ngắn (dưới nửa giây) ở giữa; vài lần tay che nhau hoặc che mặt |
| 6 | **Không ra dấu**: ngồi yên, gãi đầu, chỉnh kính, đổi tư thế |

4. Có thể bắt chước động tác trong vài clip VieSign. Nhịp tự nhiên, không đếm theo đồng hồ.
5. Người được quay phải đồng ý. Lưu video ở thư mục riêng ngoài repo và ngoài `data/`, ví dụ `D:/signora-recordings/`. Không gửi qua chat, Drive hay công cụ AI. Tên tệp không chứa tên thật.

Chốt buổi nào là `val`, buổi nào là `test` **trước khi** xem kết quả phân đoạn. Phần `test` chỉ dùng ở lần chấm cuối (SN-036), và phải gán mốc xong **trước khi** chạy `ml.eval.freeze`: tệp mốc hoặc video thêm hay sửa sau freeze bị từ chối.

## Gán mốc

Từ gốc repo, trong môi trường có PySide6:

```powershell
$env:PYTHONPATH = "src;."
python -m scripts.annotate_pauses --videos D:/signora-recordings/video --csv D:/signora-recordings/pauses.csv
```

1. Chọn clip, điền **mã** người quay (`p1`, `p2`), buổi quay, split, người gán.
2. **Bắt đầu (S)**: khung hình đầu tiên thấy tay rời tư thế nghỉ. **Kết thúc (E)**: khung hình đầu tiên tay đã dừng hẳn. Tay hạ xuống liền sau động tác thì tính vào động tác đó.
3. Chỗ giữ yên ngắn bên trong một động tác không tách thành hai.
4. Clip 6 không có mốc nào: vẫn bấm **Lưu** để ghi nhận đã xem.

| Phím | Việc |
|---|---|
| Space | Phát / dừng |
| ← / → | Lùi / tiến một khung hình |
| Shift + ← / → | Lùi / tiến một giây |
| S / E | Mốc bắt đầu / kết thúc tại khung hình đang hiện |
| Del | Xoá mốc đang chọn trong bảng |
| Ctrl + S | Lưu |

Bấm vào một ô trong bảng để nhảy tới mốc đó; bấm đúp để sửa số. Lưu lại nhiều lần không tạo dòng trùng.

## Kiểm độ lệch giữa hai người gán

An và Dương cùng gán **độc lập** 2 clip `val` (cùng tệp CSV, khác tên người gán), rồi so:

```powershell
python -m scripts.compare_annotations --csv D:/signora-recordings/pauses.csv
```

Lệnh ghép ký hiệu của hai người theo phần thời gian chung và in cho từng clip: số mốc lệch trong dung sai, lệch trung vị và tối đa, các mốc chỉ một người có, các cặp cần xem lại. "Có dấu" cho biết người thứ hai đặt mốc sớm (âm) hay muộn (dương) hơn. Từ ba người gán trở lên thì thêm `--annotators an duong`. Lệnh chỉ đọc CSV.

Hai bản lệch quá 150 ms ở nhiều mốc thì thống nhất lại cách nhìn trước khi gán tiếp. Dung sai khi chấm là 300 ms. Trước khi dò tham số, mỗi clip chỉ giữ một bản gán: chép CSV ra tệp mới rồi xoá các dòng của bản kia. Lệnh chấm báo lỗi nếu còn hai.
