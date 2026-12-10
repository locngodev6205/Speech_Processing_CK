# Triển khai thực tế

> **Phiên bản hiện hành** dùng frame 25 ms (400 mẫu), hop 10 ms (160 mẫu), overlap 60%. Mô hình được chọn trên 7 fold Train là MFCC+Delta 26 chiều, 4 state, 1 Gaussian/state. Kết quả CV 124/140 (88,57%) và Test 58/70 (82,86%). Test đã được sử dụng trước đó. Xem [đối chứng framing](../experiments/framing_comparison/README.md), gồm khóa, mô hình, CSV, đồ thị và cách tái lập baseline. Các số liệu 10 ms / 2,5 ms bên dưới mô tả phiên bản lịch sử.

| Bước | Input → Output và công thức | Mã |
|---|---|---|
| Đọc WAV | PCM16 mono 16 kHz → vector N mẫu; kiểm tra đủ năm nhãn mỗi speaker | [load_split](../src/preprocessing.py) |
| Phân đoạn | Bỏ DC; Hamming 480 mẫu, hop 160, năng lượng ngắn hạn; chọn đoạn liên tiếp dài nhất qua ngưỡng mean(E)/2; lấy 1/3 giữa | [segment](../src/preprocessing.py) |
| Chia khung | Đoạn giữa → T × 160; RMS của đoạn; hop 40, Hamming 160 mẫu | [segment và frame_gain](../src/preprocessing.py) |
| MFCC | T × 160 → 257 bin rFFT; phổ power = độ lớn bình phương / 512; 26 lọc Slaney, 0–8 kHz; 10 log10 với sàn 1e−10; DCT-II trực chuẩn giữ c0…c12 → T × 13 | [mel_bank và mfcc](../src/feature_extraction.py) |
| Delta, Delta² | Hồi quy ±2 khung trong từng WAV; lặp biên, tính lại trên Delta cho bậc hai; ghép thành T × 26 hoặc T × 39 | [delta](../src/feature_extraction.py) |
| Chuỗi | Giữ T theo từng WAV; nối theo lớp khi fit và truyền lengths để bảo toàn ranh giới | [fit_one](../src/hmm_model.py) |
| Khởi tạo | Chia pha theo thời gian, khởi tạo hỗn hợp theo trục biến thiên; π bắt đầu state 1; tự lặp hoặc sang state kế | [initialization](../src/hmm_model.py) |
| Huấn luyện | Một GMMHMM đường chéo mỗi lớp, seed theo nhãn; EM tối đa 45 vòng, ngưỡng 0,05, variance prior theo Train | [fit_models](../src/hmm_model.py), [config](../config.json) |
| Chọn cấu hình | Cùng 7 fold theo speaker; 27 tổ hợp; ưu tiên CV trung bình, khi hòa xét số tham số, hội tụ và SD | [selection](../src/evaluation.py) |
| Nhận dạng | T × d → 5 Forward log-likelihood; chọn giá trị lớn nhất. Viterbi chỉ dùng minh họa đường trạng thái | [score](../src/hmm_model.py) |
| Đánh giá | So với nhãn theo tên WAV; confusion, accuracy tổng/lớp, dự đoán và chẩn đoán EM | [final](../src/evaluation.py) |

PCA và DCT Study là phân tích riêng. Mô hình được chọn vẫn dùng MFCC của pipeline gốc. [Mã nghiên cứu](../DCT_Study/study.py)
