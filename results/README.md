# Kết quả BT1–2 cho báo cáo và slide

## Cách làm

Hai bài dùng chung cách phân đoạn. Từ mỗi WAV 16 kHz, ngưỡng năng lượng ngắn hạn −18 dB so với phân vị 95 của chính file giúp tìm vùng nguyên âm. Đặc trưng được lấy từ ⅓ giữa của vùng đó với khung 25 ms, bước 10 ms và cửa sổ Hamming. Nhóm định các thông số này qua kiểm tra trên tập train. [Hình phân đoạn trên train](waveforms_train.png)

- **BT1.** Tính độ lớn toàn bộ hệ số FFT cho từng khung, lấy trung bình theo khung rồi theo người nói. Với mỗi `N_FFT` có năm mẫu lớp. Nhãn của WAV là mẫu có khoảng cách Euclidean nhỏ nhất. [FFT 512](templates_512.png) · [FFT 1024](templates_1024.png) · [FFT 2048](templates_2048.png)
- **BT2.** Bản cơ bản giữ cách lấy trung bình của BT1 với 13 MFCC. Bản K-means học riêng `K` tâm mỗi nguyên âm từ toàn bộ vector cấp khung train. Khi nhận dạng, nhóm tự tính khoảng cách từ một vector MFCC trung bình của WAV đến `5K` tâm. Các lần chạy dùng seed `42`. [Năm mẫu MFCC cơ bản](templates_mfcc.png)

## Kết quả trên 70 WAV test

| Phương pháp | Cấu hình | Số đúng | Accuracy |
|---|---|---:|---:|
| FFT | 512, 1024, 2048 | 56/70 mỗi cấu hình | 80,00% |
| MFCC cơ bản | 13 hệ số | 57/70 | 81,43% |
| MFCC + K-means | K=2 | 63/70 | 90,00% |
| MFCC + K-means | K=3 | 60/70 | 85,71% |
| **MFCC + K-means** | **K=4** | **65/70** | **92,86%** |
| MFCC + K-means | K=5 | 61/70 | 87,14% |

Ba cấu hình FFT dự đoán giống nhau trên cả 70 WAV. Bản trình bày dùng FFT 512 vì đây là `N_FFT` nhỏ nhất trong nhóm đồng hạng. Trong ma trận FFT 512, `/a/` và `/i/` cùng nhận đúng 13/14, còn `/u/` có 5 ca sai đều thành `/i/`. Với `K=4`, `/i/`, `/o/` và `/u/` đạt 14/14, còn `/a/` sai nhiều nhất với 3 ca. Tổng hai ma trận đều là 70 và tổng đường chéo lần lượt là 56 và 65. [Accuracy chi tiết](accuracy.csv) · [Dự đoán từng WAV](predictions.csv) · [Ma trận FFT](confusion_fft.png) · [Ma trận K-means](confusion_kmeans.png)

So với FFT 512, `K=4` sửa được 12 ca và phát sinh 3 ca sai mới. Chẳng hạn với cùng người nói `32MTP`, FFT nhầm `u.wav` thành `/i/` còn `K=4` nhận đúng `/u/`. Với `a.wav`, FFT và MFCC cơ bản nhận đúng `/a/`, còn `K=4` chọn `/o/` vì tâm `/o/` gần nhất có khoảng cách 28,93, nhỏ hơn 30,26 của tâm `/a/` gần nhất. [Hình truy hai dự đoán về waveform và khoảng cách](doi_chieu_32MTP.png)

## Nội dung ghép vào slide nhóm

| Slide | Hình và ý trình bày |
|---|---|
| Phân đoạn | Dùng [waveform train](waveforms_train.png) để chỉ hai biên nguyên âm và phần ⅓ giữa. Ghi 140 WAV train và 70 WAV test. |
| BT1 | Đặt [năm mẫu FFT 512](templates_512.png) cạnh [ma trận](confusion_fft.png). Ba cấu hình đạt 80,00%, với 5 ca `/u/ → /i/`. |
| BT2 | Dùng [năm mẫu MFCC](templates_mfcc.png), bảng accuracy và [ma trận K=4](confusion_kmeans.png). Nhấn mạnh MFCC cơ bản đạt 81,43% và K=4 đạt 92,86%. |
| Ví dụ khi vấn đáp | Mở [hai WAV của `32MTP` đã đối chiếu](doi_chieu_32MTP.png) để giải thích mỗi dự đoán đi qua ⅓ giữa và phép tính khoảng cách như thế nào. |
