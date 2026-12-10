# Dữ liệu

> **Phiên bản hiện hành** dùng frame 25 ms (400 mẫu), hop 10 ms (160 mẫu), overlap 60%. Mô hình được chọn trên 7 fold Train là MFCC+Delta 26 chiều, 4 state, 1 Gaussian/state. Kết quả CV 124/140 (88,57%) và Test 58/70 (82,86%). Test đã được sử dụng trước đó. Xem [đối chứng framing](../experiments/framing_comparison/README.md), gồm khóa, mô hình, CSV, đồ thị và cách tái lập baseline. Các số liệu 10 ms / 2,5 ms bên dưới mô tả phiên bản lịch sử.

Corpus dùng chung có hai thư mục NguyenAmHuanLuyen-16k và NguyenAmKiemThu-16k, bên trong là thư mục mã người nói và năm nhãn /a e i o u/. Train gồm 28 người, 140 WAV, 28 WAV mỗi lớp. Test gồm 14 người, 70 WAV, 14 mỗi lớp. Đọc PCM16 mono 16 kHz. Băm PCM và speaker giữa Train và Test được kiểm tra rời nhau.

Train có 4.602 frame, Test 2.191 frame, và chuỗi ngắn nhất mỗi tập có 19 frame. Cửa sổ 10 ms, bước 2,5 ms. MFCC mỗi WAV có dạng T × 13, 26 hoặc 39. [Thống kê đã lưu](../results/dataset.json)

CV dùng bảy fold của Train, mỗi fold giữ bốn người. Bản ghi âm gốc và bảng ánh xạ danh tính không được đưa vào snapshot.

- Train có thời lượng WAV từ 0.495 đến 3.102 giây, trung vị 1.369 giây.

- Test có thời lượng WAV từ 0.670 đến 2.598 giây, trung vị 1.404 giây.
