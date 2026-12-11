# Đọc và diễn giải thực nghiệm BT4

<!-- extended-bt4 -->

> Phiên bản bổ sung chọn **S9_G1, tối đa 45 vòng EM**, OOF **867/1.040 (83.37%)**, Mock **86.06%**. CLI mặc định nạp bundle mới. Các nhận xét ghi trước đợt bổ sung ở phần dưới mô tả baseline S7_G2 / 45. [So sánh trước/sau](../experiments/selection/README.md) · [Lưới 24 cấu hình](../experiments/extended_states/README.md) · [Giới hạn EM](../experiments/em_iteration_study/README.md) · [Speaker I](../experiments/speaker_I_analysis/ANALYSIS.md).

<!-- extended-bt4 -->

## Phân đoạn và MFCC

- **Kiểm kê** · Hình coverage có histogram số frame và tỷ số đỉnh STE ngoài vùng quan sát. Median là 45 frame từ mỗi WAV. Tỷ số ngoài vùng chỉ xét các cửa sổ STE nằm hoàn toàn ngoài các frame được sử dụng, giúp tìm trường hợp đáng xem. Không có nhãn mốc phát âm để đo Recall của VAD.
- **Phân đoạn** · Hình A01 dùng ví dụ mặc định. Ba hình còn lại lấy các tỷ số năng lượng bị cắt cao nhất trong Train. Trục x là thời gian gốc tính bằng giây. Màu xanh đánh dấu vùng giữ có đệm, màu cam đánh dấu phần 1/3 giữa để đối chiếu BT3. Ở O37 “Bài”, phần màu cam chỉ phủ một phần đoạn có năng lượng và cấu trúc phổ; từ có tín hiệu còn lại ở hai phía. Spectrogram trước và sau dùng cùng thang dB. Không dùng tỷ số STE để khẳng định phần ngoài vùng hoàn toàn không chứa âm yếu.
- **MFCC** · Hình A01 “Chủ” chọn một frame giữa chuỗi. Hai frame liền nhau chồng 15 ms. Hamming làm nhỏ biên, power phản ánh phân bố năng lượng theo Hz. Mel nén 257 bin thành 26 băng có độ rộng thay đổi. Log-Mel làm việc trên thang dB và DCT-II tập trung biến thiên đường bao phổ vào các hệ số thấp. Ba heatmap dưới cùng cho thấy Delta và Delta-Delta thay đổi theo thời gian và ma trận T × 39 gồm cả đặc trưng tĩnh và động. Một sắc độ giữa hai heatmap động dùng thang giá trị của riêng panel.

## GMM-HMM, Forward và Viterbi

- **Gaussian** · Tâm và ellipse một độ lệch chuẩn được chiếu lên c1–c2. Ký hiệu s.m là vị trí state và mixture. Cùng miền trục qua các snapshot giúp thấy mean và variance dịch theo EM. Biểu đồ phía dưới tách mean, variance, trọng số hỗn hợp và xác suất tự lặp. Xem CSV Gaussian để đọc số cụ thể, vì 37 chiều khác nằm ngoài hình chiếu.
- **EM** · Mỗi đường là một từ, trục x là vòng lặp, trục y là log-likelihood theo frame. Các lớp có phân bố và lượng dữ liệu khác nhau, nên dùng hình này để theo dõi xu hướng trong cùng một mô hình. Log trong `final_em.json` có tổng điểm thô, số frame và trạng thái dừng. Lượt dừng khi giảm likelihood được báo riêng.
- **Viterbi** · Trục x dùng thời gian gốc, vạch đứt là chuyển state. Heatmap MFCC và waveform ghép đúng theo tâm frame. State học được là pha tiềm ẩn theo thứ tự. Không có nhãn âm vị để đối chiếu từng đoạn.
- **Forward** · Mỗi cột là một mô hình chấm cùng WAV Mock. Trục y trừ đi điểm cao nhất để nhìn chênh lệch. Model được chọn từ argmax trên 52 cột. Hình lỗi Mock xếp cạnh WAV của nhãn nhầm từ cùng speaker để so sánh thời lượng, waveform và cấu trúc MFCC. Đây là đối chiếu mô tả, chưa chứng minh quan hệ nhân quả.

## Chọn cấu hình và đọc lỗi

- **Grid** · Heatmap ô state × mixture và hai đường cắt theo từng tham số dùng cùng người nói và cùng cache. Biểu đồ chi phí dùng số tham số tự do của cả 52 HMM. Thời gian fit là tổng của năm lượt chạy song song, có ảnh hưởng của tranh chấp CPU. Dùng bảng xếp hạng để xác định cấu hình thắng và độ phân tán giữa fold.
- **Validation** · Confusion matrix 52 × 52 có hàng là mã thật, cột là mã dự đoán. Ma trận thu gọn bỏ đường chéo để đọc các nhầm lẫn lớn. Bar theo speaker và từ dùng chung dự đoán OOF. Scatter c1–c2 chọn lớp từ các cặp bị nhầm trong OOF và vẽ frame Train; vùng chồng lấn trên hai chiều không xác định mức phân tách trong không gian 39 chiều.
- **Test** · Sơ đồ quy trình minh họa CLI đã chuẩn bị. Dữ liệu đánh giá hiện có là OOF và Mock. Chỉ dữ liệu test do giảng viên cấp mới được dùng cho kết quả Test chính thức.

Các số liệu cụ thể, cặp nhầm và trạng thái hội tụ nằm trong [kết quả thực nghiệm](EXPERIMENT_RESULTS.md).

**Đánh đổi mô hình.** Tăng state cho phép chia một từ thành nhiều pha phát âm theo thứ tự, nhưng phân tán quan sát của mỗi lớp vào nhiều nhóm. Tăng mixture giữ nguyên số pha, cho phép nhiều cụm quan sát cùng tồn tại trong một pha, đồng thời tăng số mean, variance và weight cần fit. BT4 chỉ có 16 WAV/từ trong mỗi fold fit. Số frame nhiều hơn số WAV, song các frame có tương quan. Accuracy ngoài fold cùng số nhóm bị nhầm là bằng chứng thực nghiệm cho khả năng tổng quát, vì speaker validation vắng mặt khi ước lượng tham số. Kết luận không ngoại suy sang điều kiện ghi âm và cộng đồng người nói khác.

**Độ đệm biên.** Mỗi cột biểu thị số WAV có ít nhất một cửa sổ STE ngoài vùng đạt từ 1% đỉnh WAV. Cột giảm mạnh từ 538 xuống 23 khi thêm 100 ms. Đệm 150 ms còn 16 cờ, với cùng tỷ số cực đại 3,38%. Phép kiểm tra này giải thích đánh đổi về khoảng lặng giữ thêm và mức năng lượng có thể bị cắt. Mọi cấu hình HMM đều dùng đệm 100 ms.

**Xu hướng trong lưới.** Với 2 Gaussian/state, accuracy tăng từ 79,62% (3 state) lên 83,08% (7 state). Với 7 state cố định, accuracy theo 1 / 2 / 3 Gaussian lần lượt là 80,87% / 83,08% / 80,58%. Tăng từ 2 lên 3 Gaussian thêm 28.756 tham số và giảm 2,50 điểm phần trăm trong OOF. Vì vậy, tăng số mixture không cho kết quả tăng đều. Cấu hình thắng nằm ở biên 7 state của dải đã khảo sát. Lưới này không xác định kết quả ngoài 3–7 state.

**Khác biệt giữa speaker.** Speaker I chỉ đạt 10/52 và đóng góp 42/176 lỗi OOF. Trong 42 lỗi đó, có 9 bản ghi bị dồn về “Thổ địa” và 6 về “Trước”. Vùng giữ của I có median 415 ms; median RMS vùng khoảng 0,052, tỷ số RMS vùng giữ so với ngoài vùng khoảng 25,7 dB, và median tỷ lệ mẫu sát clipping bằng 0. Đây là các đại lượng mô tả tín hiệu, chưa đủ để kết luận lỗi do cường độ, giọng địa phương hoặc thiết bị. Tỷ số RMS dùng vùng ngoài do VAD xác định, nên không coi là phép đo SNR có nhãn. [Audit speaker](../results/speaker_acoustic_diagnostics.csv)

**Đối chiếu lỗi cụ thể.** Mock fold 1 chấm J02 “Về” thành “Hủy”. So với J25 “Hủy” của cùng speaker, vùng giữ của J02 dài 590 ms và có 57 frame, J25 dài 500 ms và có 48 frame. Hai hình dùng cùng thang màu MFCC. Điểm tốt nhất hơn điểm thứ hai 69,44 đơn vị log-likelihood, dù nhãn dự đoán sai. Việc quan sát khác biệt thời lượng giúp đọc hình, nhưng không đủ để quy lỗi cho độ dài hoặc cách phát âm.
