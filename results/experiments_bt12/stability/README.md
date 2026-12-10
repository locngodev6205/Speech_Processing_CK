# Đổi cách khởi tạo tâm có đổi kết luận về K?

Ở seed 42 của baseline, K=2 nhận đúng 117 WAV và K=4 nhận đúng 116. Khoảng cách một WAV đặt ra câu hỏi liệu thứ hạng có đảo khi đổi tâm ban đầu.

Giữ nguyên MFCC, khoảng cách Euclid, 10 lần khởi tạo cho mỗi lần học và 4 fold theo người nói. Mỗi fold học trên 21 người, chấm 7 người. Chỉ thay K, cách chọn tâm ban đầu và seed (0–8, 42). Chạy lại từ gốc repo bằng `python -m experiments.stability`.

| Khởi tạo | Đúng trên 140 WAV, K=2 | Đúng trên 140 WAV, K=4 | K=2 thắng / hòa / thua K=4 | WAV đổi nhãn qua các seed, K=2 / K=4 |
|---|---:|---:|---:|---:|
| Greedy k-means++ | 117–118 | 114–118 | 7 / 3 / 0 | 2 / 13 |
| Ngẫu nhiên | 117–118 | 114–118 | 7 / 1 / 2 | 6 / 7 |

Với greedy k-means++, K=2 cho nhãn ổn định hơn K=4 trên 10 seed đã thử. Khi khởi tạo ngẫu nhiên, K=4 vượt K=2 ở seed 2 và 3. So sánh từng cặp dùng cùng seed và cùng WAV. Cả 10 lượt đều dùng lại 28 người nên kết quả mô tả độ nhạy với khởi tạo trên tập này.

Mỗi lần chọn thêm một tâm, greedy k-means++ thử nhiều ứng viên rồi lấy ứng viên giúp giảm tổng bình phương khoảng cách nhiều nhất. Sau khi đã chọn đủ tâm ban đầu, K-means mới lặp bước gán cụm và cập nhật tâm. Tham số `n_init=10` điều khiển số lần chạy lại toàn bộ quá trình. [Arthur & Vassilvitskii, mục 7](https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf#page=8) · [Tài liệu scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html)

[Biểu đồ theo seed](seed_scores.png) · [Số đúng từng cấu hình](scores.csv) · [Nhãn dự đoán từng WAV](predictions.csv) · [Bảng tổng hợp](summary.csv)
