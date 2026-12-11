# Mô hình chính thức trước và sau

| Chỉ số | Trước | Sau |
|---|---:|---:|
| State | 7 | 9 |
| Gaussian/state | 2 | 1 |
| Max iter | 45 | 45 |
| WAV đúng | 864 | 867 |
| Tham số | 57460 | 36920 |
| Speaker ≥80% | 11 | 11 |
| Speaker đạt 100% | 7 | 5 |
| CV | 83.08% | 83.37% |
| SD fold | 10.12% | 9.64% |
| Speaker I | 19.23% | 19.23% |
| Speaker thấp nhất | 19.23% | 19.23% |
| Median speaker | 94.23% | 90.38% |
| SD giữa speaker | 20.45% | 19.71% |
| EM dừng theo ngưỡng | 40/52 | 41/52 |
| EM chạm giới hạn | 11/52 | 11/52 |
| EM giảm likelihood | 1/52 | 0/52 |
| Mock Test | 84.13% | 86.06% |
| Refit toàn Train (s) | 122.07 | 17.15 |

Chọn theo đủ 5 fold, accuracy, số tham số, độ ổn định fit, SD fold, rồi chi phí huấn luyện. Hình trái đặt OOF, speaker I, median và min lên cùng thang %. Hình phải là số tham số tự do. Thời gian refit cũ chạy tuần tự, refit mới chia tối đa 10 worker theo từ; không dùng tỷ số này để kết luận kiến trúc nhanh hơn. Các fold đã được dùng nhiều lần để chọn mô hình, vì vậy điểm tốt nhất là kết quả model selection trên Train. Mock là diễn tập fold 1, Test chính thức chờ giảng viên.
