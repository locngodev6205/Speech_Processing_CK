# Tổng quan BT4

BT3 phân lớp năm nguyên âm từ vùng 1/3 giữa. BT4 nhận dạng 52 mục trong từ vựng bằng cả phần phát âm của từ. Phụ âm đầu, phụ âm cuối và khoảng vô thanh trong từ có thể phân biệt các lớp. Mỗi WAV tạo ma trận T × 39. HMM học phân bố tại từng vị trí trong tiến trình phát âm và xác suất chuyển giữa các vị trí. Trung bình MFCC sẽ đánh mất trật tự, vì hoán vị frame cho cùng vector trung bình.

Đề BT4 cố định 39 chiều và khảo sát số state, 1–3 mixture. Thực nghiệm cố định 16 kHz, Hamming 25 ms, hop 10 ms, FFT 512, 26 Mel và diagonal covariance. Lưới 3–7 state × 1–3 mixture chạy năm fold độc lập người nói. Quyết định mô hình dựa trên dự đoán OOF. Thuật toán Forward chọn nhãn, Viterbi giải mã lộ trình state để giải thích.

Nguồn đọc là mục Bài 4 trong đề K23KTMT, CITA 2017 mục 3–4, tài liệu tiếng nói rời rạc với HMM của giảng viên và tài liệu BT3 hiện hành. CITA khảo sát 3–7 state với MFCC 39 chiều và diagonal covariance trong cấu hình HTK, gồm 12 hệ số và năng lượng. BT4 giữ cách tính c0 của BT3 và chọn 1–3 mixture theo đề.
