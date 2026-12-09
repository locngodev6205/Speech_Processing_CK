# BT1 · Đánh giá lại ba cấu hình đã chốt

Cùng 70 WAV Test đã dùng trước đây. Ba cấu hình được xác định từ khảo sát Train trước khi chạy lần này. Với mỗi cấu hình và NFFT, học lại đúng năm centroid trên cả 140 WAV Train. Giữ riêng một người mỗi fold LOSO. Chạy từ BT1 bằng `MPLBACKEND=Agg python preprocessing_test.py`.

## Accuracy, số frame và chi phí

| Cấu hình | NFFT | LOSO đúng / 140 | Test đúng / 70 | Frame Train / Test / Tổng | ms Train / Test / Tổng |
|---|---:|---:|---:|---:|---:|
| Baseline 1/3 · 25/10 ms | 512 | 125 · 89.29% | 60 · 85.71% | 988 / 466 / 1454 | 9.67 / 4.28 / 13.95 |
| Baseline 1/3 · 25/10 ms | 1024 | 125 · 89.29% | 60 · 85.71% | 988 / 466 / 1454 | 12.23 / 5.95 / 18.18 |
| Baseline 1/3 · 25/10 ms | 2048 | 125 · 89.29% | 60 · 85.71% | 988 / 466 / 1454 | 20.35 / 10.10 / 30.45 |
| 1/3 · 10/2,5 ms | 512 | 128 · 91.43% | 64 · 91.43% | 4602 / 2191 / 6793 | 21.13 / 9.89 / 31.02 |
| 1/3 · 10/2,5 ms | 1024 | 128 · 91.43% | 64 · 91.43% | 4602 / 2191 / 6793 | 39.32 / 19.50 / 58.82 |
| 1/3 · 10/2,5 ms | 2048 | 128 · 91.43% | 64 · 91.43% | 4602 / 2191 / 6793 | 76.31 / 37.05 / 113.36 |
| 100% · 10/2,5 ms | 512 | 130 · 92.86% | 63 · 90.00% | 14788 / 7066 / 21854 | 61.90 / 28.71 / 90.61 |
| 100% · 10/2,5 ms | 1024 | 130 · 92.86% | 63 · 90.00% | 14788 / 7066 / 21854 | 122.84 / 61.28 / 184.11 |
| 100% · 10/2,5 ms | 2048 | 130 · 92.86% | 63 · 90.00% | 14788 / 7066 / 21854 | 273.60 / 128.29 / 401.88 |

Đo riêng trên Train và Test đã nạp sẵn, trung vị 7 lượt. Khoảng đo gồm chia frame, RMS, FFT, gộp phổ và ghi nhận thống kê trong bộ nhớ. Không gồm đọc WAV, phân đoạn, LOSO, học centroid hay chấm Test. Cột tổng là tổng hai trung vị, tính bằng ms.

## WAV đổi dự đoán so với baseline

Các thay đổi giống nhau ở cả ba NFFT. Cả hai cấu hình mới có 0 WAV đúng → sai và 0 WAV đổi giữa hai nhãn sai.

| WAV gốc | Nhãn thật | Baseline | Giữ 1/3 · 10/2,5 ms | Giữ 100% · 10/2,5 ms |
|---|---|---|---|---|
| [36MAQ/o.wav](</home/locngodev/Documents/Knowledge Lab/speech/CK/Dataset_vowels/NguyenAmKiemThu-16k/36MAQ/o.wav>) | /o/ | /a/ | /o/ | /o/ |
| [40MHS/o.wav](</home/locngodev/Documents/Knowledge Lab/speech/CK/Dataset_vowels/NguyenAmKiemThu-16k/40MHS/o.wav>) | /o/ | /e/ | /o/ | /o/ |
| [40MHS/u.wav](</home/locngodev/Documents/Knowledge Lab/speech/CK/Dataset_vowels/NguyenAmKiemThu-16k/40MHS/u.wav>) | /u/ | /i/ | /u/ | /i/ |
| [41MVS/u.wav](</home/locngodev/Documents/Knowledge Lab/speech/CK/Dataset_vowels/NguyenAmKiemThu-16k/41MVS/u.wav>) | /u/ | /i/ | /u/ | /u/ |

## Diễn giải

- Giữ 1/3, frame 10 ms, hop 2,5 ms tăng 3/140 trên LOSO và 4/70 trên Test, tương ứng +2,14 và +5,71 điểm phần trăm. Mức cải thiện quan sát được duy trì trên Test đã dùng.
- Giữ 100% tăng 5/140 trên LOSO và 3/70 trên Test, tương ứng +3,57 và +4,29 điểm phần trăm. Xếp hạng hai phương pháp đổi theo tập. Giữ 1/3 đúng thêm `40MHS/u.wav` so với giữ 100%.
- Ca `42FQT/i.wav` vẫn được nhận thành /u/ ở cả ba cấu hình và cả ba NFFT. Toàn bộ 3 lỗi /i/ → /u/ vẫn còn. Các sửa lỗi quan sát được đến từ /o/ và /u/.
- Cấu hình 1/3 dùng khoảng 4,67 lần số frame của baseline trên Train + Test. Cấu hình 100% dùng khoảng 15,03 lần. Độ chính xác trên một bộ Test đã từng được dùng và mức khác biệt 1–4 WAV chưa xác nhận ưu thế trên nhóm người nói độc lập khác. Cấu hình 100% chỉ phục vụ nghiên cứu vì đề quy định giữ 1/3.

[CSV tóm tắt](summary.csv) · [Ma trận dạng CSV](confusion.csv) · [Mọi dự đoán và khoảng cách](predictions.csv) · [WAV đổi dự đoán theo NFFT](changes.csv) · [Centroid cho 9 cấu hình/NFFT](centroids.npz)

[Đồ thị LOSO–Test](loso_vs_test.png) · [9 ma trận nhầm lẫn](confusions.png)
