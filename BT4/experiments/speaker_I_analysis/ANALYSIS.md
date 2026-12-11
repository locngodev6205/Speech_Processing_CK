# Phân tích speaker I

Không thấy file thiếu, lỗi đọc, lệch mã hoặc sai metadata. Kiểm tra nội dung phát âm bằng nghe thủ công chưa thực hiện, nên chưa xác nhận nhãn theo âm thanh.

- **Âm học.** Hộp là phân phối theo WAV của I, A, G, O và nhóm 19 speaker còn lại. Median vùng giữ I 415 ms, nhóm còn lại 470 ms. Tỷ số RMS vùng trong/ngoài 25.7 và 32.6 dB. Median spectral centroid vùng giữ của I là 732 Hz, nhóm còn lại 971 Hz. RMS thô có thể phụ thuộc mức ghi âm; tỷ số vùng trong/ngoài dùng biên VAD, không phải SNR có nhãn.
- **Phân đoạn.** Hình waveform, STE, spectrogram và MFCC có vạch biên xanh và cùng thang khi đối chiếu hai bản thu một từ. STE chuẩn hóa theo đỉnh từng WAV. Dấu hiệu năng lượng ngoài vùng giữ chỉ là cờ chẩn đoán, không thay thế đánh dấu âm vị.
- **MFCC.** Hình c1–c2 là chiếu trực tiếp hai hệ số. Ba nhóm MFCC tĩnh, Delta, Delta-Delta vẽ mean ± SD theo hệ số. CSV đo độ lệch mean của từng block theo variance Train fold 2 đối với nhãn thật và nhãn dự đoán. Đây là phép so sánh đặc trưng, không phải phân rã likelihood HMM.
- **Forward.** Top-1 10/52, top-3 24/52, top-5 29/52, median hạng thật 4.0. Hình trái đếm WAV theo hạng thật. Hình phải đếm nhãn dự đoán, gồm Thổ địa 10 lần (9 sai); Trước 7 lần (6 sai); Hủy 5 lần (4 sai). Margin là chênh điểm log-likelihood.
- **Mô hình.** Median của median variance diagonal theo component là 3.471 cho Thổ địa và 2.243 cho Trước. Median qua 52 lớp là 1.822. CSV tham số có trọng số, tự lặp và chuyển tiếp. CSV Viterbi lưu state theo frame cùng score thô và theo frame trong bảng dự đoán. Độ rộng quan sát này không tự chứng minh rằng variance, transition hoặc một block MFCC gây ra nhầm lẫn.

**Độ nhạy theo block.** Mỗi điểm so biên thật trừ top-1 gốc của cùng một WAV sai, trước và sau khi bỏ một block 13 chiều khỏi Gaussian. Vạch ngang 0 là nơi hai nhãn đổi thứ tự. Đường chéo là biên giống nhau. Không refit, không đổi pipeline chính thức và không dùng các điểm này để chọn cấu hình. static: đổi biên median +2.56/frame, đảo thứ tự cặp 12/42 · delta: đổi biên median +0.51/frame, đảo thứ tự cặp 2/42 · delta2: đổi biên median +0.68/frame, đảo thứ tự cặp 6/42. Do Forward tổng qua mixture và state, đây là phép thử độ nhạy, không phải phép cộng độc lập ba đóng góp.

Bằng chứng xác nhận chênh lệch phân bố và lỗi tập trung, chưa xác định lỗi gán nhãn, giọng địa phương, thiết bị hoặc nguyên nhân chính xác. Tất cả 52 WAV của speaker I tiếp tục tham gia đánh giá ở fold 2.
