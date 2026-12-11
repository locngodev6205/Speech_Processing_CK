# Chọn minh chứng để trình bày BT4 độc lập

Phần chính nên dùng: bảng fold, biên phân đoạn, sơ đồ MFCC kèm hình 39 chiều, chia pha khởi tạo, transition 9 state, posterior hoặc snapshot, 52 điểm trên một WAV Mock, heatmap chọn model và OOF theo speaker.

Phụ lục giữ DCT, phép thay số Delta/Delta-Delta, Gaussian ban đầu, mean/variance/transition theo vòng, trellis có số, Viterbi của ví dụ sai, ma trận 52 × 52 và chẩn đoán speaker I. Với người hỏi về đệm biên, dùng hai ngưỡng đặt cạnh nhau và đồ thị 538/74/23/16.

Câu hỏi dễ gặp: Vì sao có hai kích thước cửa sổ? Cộng 112 mẫu 0 thay đổi điều gì? Tại sao mẫu số Delta là 10? Gamma khác Viterbi ra sao? Vì sao diagonal có ellipse song song trục? Forward tổng qua state cuối theo cách nào? Khi người nói I được chấm, I có xuất hiện lúc fit không?

Minh chứng chưa có nhãn âm vị/căn chỉnh biên thủ công, chưa kết luận nguyên nhân của speaker I và chưa có Test chính thức.
