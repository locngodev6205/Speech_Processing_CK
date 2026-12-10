# Ảnh hưởng của framing lên MFCC và GMM-HMM

## Thiết kế

So sánh 10 ms / 2,5 ms và 25 ms / 10 ms trên cùng 140 WAV Train, 70 WAV Test và bảy fold tách theo người nói. Hai tham số đổi đồng thời. Các bước phân đoạn bằng năng lượng, giữ 1/3, chuẩn hóa, Hamming, nguồn phổ Power, NFFT 512, 26 bộ lọc Slaney, log, DCT, seed và điều kiện EM giữ nguyên. So sánh mô hình cố định được đọc riêng với so sánh hai mô hình được CV chọn. Bảng Test dùng các mô hình fit trên toàn Train. Test này đã được sử dụng trong thực nghiệm trước.

## Đọc các hình WP01

1. **Cách chia frame.** Hai hàng dùng cùng vùng giữa của `01MDA/a.wav`, dài 60 ms. Có 21 frame 10 ms và 4 frame 25 ms. Phần giao giữa hai frame kề nhau dài 7,5 ms và 15 ms tương ứng. Tính theo tỷ lệ độ dài thì overlap lần lượt là 75% và 60%.
2. **Hamming, FFT và power.** Hai tâm ở 520 và 522,5 ms trên trục thời gian của WAV. Lưới FFT có bước 16.000/512 = 31,25 Hz ở cả hai phổ. Cửa sổ quan sát 25 ms cho đỉnh harmonic hẹp hơn nếu tín hiệu đủ gần dừng. Bề rộng main lobe của Hamming xấp xỉ 4/T giữa hai điểm triệt đầu tiên, tức khoảng 400 và 160 Hz. Zero-padding 352 hoặc 112 mẫu chỉ lấy mẫu phổ dày hơn. Đỉnh ở một frame nguyên âm là kết quả của nhiều thành phần cùng đường bao phổ. So sánh mức power thô cần tính đến tổng trọng số và độ dài cửa sổ thay đổi. [Harris, 1978](https://ieeexplore.ieee.org/document/1455106/)
3. **Chuỗi MFCC.** Cả hai heatmap dùng 13 hệ số mỗi frame và cùng thang màu. Chuỗi 21 vector cho nhiều thời điểm quan sát hơn chuỗi 4 vector. Frame dài tổng hợp thông tin trên vùng rộng hơn, có thể làm mượt thay đổi nhanh. Pearson trung bình của 13 hệ số giữa frame liên tiếp trên Train là 0,918 và 0,962, tính từ cặp trong từng WAV rồi gom theo hệ số. Trong tập nguyên âm ổn định này, tương quan thực đo tăng dù tỷ lệ overlap giảm. Thí nghiệm này chưa cô lập nguyên nhân của chênh lệch tương quan.
4. **Phân bố số frame.** Tổng 6.793 xuống 1.454 (−78,60%), trung bình mỗi WAV 32,35 xuống 6,92. Train 4.602 xuống 988 (−78,53%), median 34 xuống 7, khoảng 19–49 xuống 4–11, SD 7,26 xuống 1,81. Test 2.191 xuống 466, median 32 xuống 7, khoảng 19–43 xuống 4–10, SD 5,96 xuống 1,46. Bảng theo từng nguyên âm và từng WAV nằm ở [frame_summary.csv](frame_summary.csv) và [frame_statistics.csv](frame_statistics.csv).
5. **Accuracy.** Nhóm C1/C2/C3/D cũ giữ số chiều và topology cố định. D chọn lại đổi cả framing và số chiều. So sánh hai nhóm trả lời hai câu hỏi khác nhau.

## WP02–WP03 — Kết quả dự đoán

| Đối chứng | CV 10 / 2,5 | CV 25 / 10 | Δ CV (đpt) | Test 10 / 2,5 | Test 25 / 10 | Δ Test (đpt) |
|---|---:|---:|---:|---:|---:|---:|
| C1, 13–3–1 | 88,57% | 87,14% | −1,43 | 92,86% | 94,29% | +1,43 |
| C2, 26–3–1 | 87,14% | 84,29% | −2,86 | 87,14% | 90,00% | +2,86 |
| C3, 39–3–1 | 87,14% | 84,29% | −2,86 | 91,43% | 87,14% | −4,29 |
| D cũ, 13–4–1 | 89,29% | 86,43% | −2,86 | 90,00% | 92,86% | +2,86 |
| D được chọn riêng | 89,29% | 88,57% | −0,71 | 90,00% | 82,86% | −7,14 |

CV của hai model D được chọn theo fold 1–7 lần lượt là 95/85/90/85/90/90/90% và 95/85/80/90/90/95/85%. Có hai fold tăng, hai giảm và ba ngang. Test /i/ tăng từ 12 lên 14 WAV đúng, /e/ giữ 11, /a/ giảm 13 xuống 11, /o/ giảm 13 xuống 10, /u/ giảm 14 xuống 12. Hai WAV chuyển sai sang đúng và bảy WAV theo chiều ngược lại. [Các dự đoán thay đổi của từng đối chứng](changed_predictions.csv)

Lưới gồm 27 tổ hợp và cả bảy fold đều chạy được với cấu hình mới. Số state (4) và Gaussian/state (1) của mô hình được chọn giữ nguyên. Số chiều tăng từ 13 lên 26 vì cấu hình có Delta đạt CV cao nhất trong lưới mới. Dữ liệu CV và Test cho thứ hạng khác nhau. Test chỉ dùng để báo cáo và không tham gia quyết định.

## WP04 — Diễn giải và giới hạn

- **Delta.** Cùng hồi quy ±2 frame, bán kính thời gian tăng từ 5 lên 20 ms. Delta-Delta lặp phép tính nên phạm vi tối đa tăng từ ±10 lên ±40 ms. Đạo hàm được tính từng WAV, với lặp biên khi chỉ số vượt giới hạn. Với chuỗi 4 frame, mọi vị trí đều chạm biên khi tính Delta. C1 và C2 tăng Test, C3 giảm Test. Hiện tượng chạm biên và thay đổi thang thời gian có thể góp phần làm đổi dự đoán. Cần thí nghiệm riêng để quy trách nhiệm cho Delta hoặc Delta-Delta.
- **Khả thi.** Vùng giữ lại ngắn nhất là 907 mẫu (56,69 ms), nên cả 210 WAV đều đủ 25 ms và được giữ nguyên. Có 17 Train và 7 Test chỉ có 4 frame. Khi chia để khởi tạo 5 state, các WAV này không đóng góp cho state cuối. Khởi tạo gom frame theo nguyên âm và state trên các WAV Train của fold. Nhóm nhỏ nhất trước EM có 6 frame/mixture với 25 ms và 43 với 10 ms. Tất cả tổ hợp có dữ liệu khởi tạo. Biên độ dự phòng nhỏ hơn và có thể cho ước lượng Gaussian nhạy hơn với từng WAV. [Số frame khởi tạo theo fold/state](initialization_audit.csv)
- **Transition.** So sánh D cũ ở hai framing giữ đúng 13–4–1. Xác suất tự lặp trung bình theo năm nguyên âm ở ba state đầu đổi từ 0,915 / 0,938 / 0,954 sang 0,795 / 0,724 / 0,889. State cuối vẫn hấp thụ. Mỗi bước ở hai mô hình cách nhau 2,5 và 10 ms nên xác suất theo bước có đơn vị thời gian khác nhau. State là vị trí tiềm ẩn trong trình tự, chưa có nhãn âm học để gán tên cho từng state.
- **EM và chi phí.** Với D được chọn riêng, 28/35 và 24/35 lượt fit CV dừng theo ngưỡng. Lần lượt 7 và 11 lượt phát hiện likelihood giảm, không có lượt thất bại hoặc chạm giới hạn iteration. Model mới có 1.055 tham số so với 535 vì đầu vào tăng gấp đôi số chiều. Fit toàn Train mất khoảng 1,79 s so với 1,86 s trong lần đo này, nhưng qua các fold, median fit là 2,220 s so với 1,115 s. Do đổi số chiều và có sai số đo thời gian, số frame ít hơn không bảo đảm train nhanh hơn. [Bảng chi phí và hội tụ](comparison.csv)
- **Likelihood.** Bảng EM lưu tổng điểm, số observation, điểm trung bình/frame và chênh lệch qua từng iteration. Tổng điểm lệ thuộc độ dài chuỗi. Điểm/frame vẫn phụ thuộc số chiều, phân bố đặc trưng và tương quan giữa frame. Dùng accuracy và dự đoán để đánh giá nhận dạng giữa framing. [Lịch sử EM](log_likelihood_tracks.csv)

Kết quả chỉ áp dụng cho dữ liệu và lưới đã chạy. Cấu hình mặc định chuyển sang 25 / 10 ms theo quyết định của người dùng. CV chọn HMM cho framing mới, còn kết quả 58/70 phản ánh đánh giá lại trên Test từng sử dụng.
