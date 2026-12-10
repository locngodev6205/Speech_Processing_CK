# BT2 · Nhận dạng nguyên âm bằng MFCC và K-means

**Kết quả để đưa vào báo cáo.** Theo đề, MFCC một mẫu mỗi âm đạt 57/70. Cao nhất trong bốn cấu hình K-means theo đề là K=4 với 65/70. Ở phần cải tiến, chuẩn hóa từng hệ số cho bộ một mẫu mỗi âm đạt 68/70 (97,14%). Biến thể này được chọn từ validation trước khi chấm lại test. [Bảng theo đề](../accuracy.csv) · [Bảng mở rộng](final/scores.csv)

### Từ WAV đến nhãn

Dùng ⅓ giữa nguyên âm giống BT1. Mỗi khung qua Hamming, phổ công suất FFT 512 một phía, 40 bộ lọc Mel, log công suất và DCT-II trực chuẩn. Giữ c0…c12 theo thứ tự thời gian. Mỗi file cho một ma trận T × 13. Bản cơ bản lấy trung bình theo khung thành một vector/file rồi lấy trung bình đều theo người thành năm mẫu lớp. [Năm vector mẫu](../templates_mfcc.png)

K-means học riêng K tâm cho từng âm từ tất cả các vector **cấp khung** của âm ấy trên train. Lúc dự đoán, một file đóng góp **một vector trung bình**, chương trình tự tính 5K khoảng cách Euclidean và chọn nhãn của tâm gần nhất. Seed 42, khởi tạo k-means++, 10 lần khởi tạo, thuật toán Lloyd. Phần BT3 vẫn lấy được cả chuỗi MFCC. [Giao diện dùng chung](../../speech_processing/MFCC.md)

| Cấu hình theo đề | Số đúng / 70 | Accuracy |
|---|---:|---:|
| MFCC · một mẫu mỗi âm | 57 | 81,43% |
| K-means · K=2 | 63 | 90,00% |
| K-means · K=3 | 60 | 85,71% |
| K-means · K=4 | 65 | 92,86% |
| K-means · K=5 | 61 | 87,14% |

Ma trận K=4 có tổng 70, đường chéo 65. Các âm /i/, /o/, /u/ đều đúng 14/14. Âm /a/ sai nhiều nhất với 3 ca. Trên validation, số đúng của K=2,3,4,5 lần lượt là 117, 108, 116, 111 trên 140. Vì vậy nhóm khóa **K=2** cho tất cả đối chứng cải tiến. [Ma trận theo đề](../confusion_kmeans.png) · [Mốc khóa K](base/k_lock.json)

| Phép thử | Validation gốc → mới / 140 | Số fold tăng | Quyết định | Test gốc → mới / 70 |
|---|---:|---:|---|---:|
| Một mẫu mỗi âm · RMS | 106 → 124 | 3/4 | Đạt ngưỡng, xếp sau chuẩn hóa hệ số | Chỉ dùng kết quả validation để xếp |
| Một mẫu mỗi âm · chuẩn hóa hệ số | 106 → 126 | 3/4 | Chọn | 57 → 68 |
| K=2 · RMS | 117 → 124 | 3/4 | Chọn | 63 → 65 |
| K=2 · chuẩn hóa hệ số | 117 → 119 | 1/4 | Bỏ | — |
| Phụ lục · cepstral Mel nén lũy thừa | 106 → 118 | 4/4 | Giữ ở phần mở rộng | 57 → 61 |

Chuẩn hóa theo từng chiều dùng mean/std học từ train của chính fold. Với một mẫu mỗi âm, mỗi WAV train cho một quan sát khi fit scaler. Với K-means, mỗi khung train cho một quan sát, các tâm được học lại trong không gian mới. Riêng fold 1, c0 chiếm 58,96% tổng khoảng cách bình phương tới mẫu lớp thật của bản cơ bản. Sau chuẩn hóa, tỷ lệ này còn 10,83%. Trên test, bản một mẫu chuẩn hóa sửa được 11 lỗi và giữ đúng cả 57 file gốc đã đúng. Hai lỗi còn lại là `35MMQ/a.wav` → /o/ và `40MHS/o.wav` → /e/. K-means K=2 + RMS sửa 4 ca, sai thêm 2 ca. [Đóng góp từng hệ số](scaled/scales_and_contributions.csv) · [Đối chiếu từng file](final/paired.csv)

### Hình và giới hạn để trình bày

Hình trái chiếu các khung train và các tâm đã học lên c1–c2. Bộ nhận dạng vẫn tính khoảng cách trong 13 chiều. Hình phải cho thấy SSE qua các vòng Lloyd của **một lần khởi tạo minh họa**, trên chính khung train và K của cấu hình đã khóa. SSE cộng tất cả khoảng cách bình phương từ các khung của một âm đến tâm được gán. [Hình cho slide](final/kmeans_geometry.png) · [Dữ liệu SSE](final/lloyd_sse.csv)

Ở phụ lục, nhóm giữ nguyên phổ công suất Mel và DCT, thay log bằng lũy thừa 1/15 theo ý tưởng trong phương trình (19) của Kim & Stern. Tên phù hợp là **đặc trưng cepstral Mel nén lũy thừa, 13 chiều**. Thí nghiệm đánh giá đúng một khối xử lý của bài báo trên tập nguyên âm của nhóm. [Kim & Stern, 2016](https://www.cs.cmu.edu/~robust/Papers/KimStern16.pdf)

Tập test 14 người đã được xem trong giai đoạn baseline và thăm dò RMS. Nhóm dùng validation tách người nói để chốt biến thể. Các chênh lệch trên test là mô tả trên bộ đã biết. Ngưỡng giữ của nhóm là tăng ít nhất 1,5 điểm phần trăm và tăng nghiêm ngặt ở ít nhất 3/4 fold. Ngưỡng này phục vụ quyết định thực nghiệm.
Phụ lục cho phần vấn đáp so sánh hai cách khởi tạo trên cùng bốn fold. [Kết quả theo 10 seed và số WAV đổi nhãn](stability/README.md)
