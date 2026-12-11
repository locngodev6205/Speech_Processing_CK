# Từng bước trong mã nguồn

<!-- extended-bt4 -->

> Phiên bản bổ sung chọn **S9_G1, tối đa 45 vòng EM**, OOF **867/1.040 (83.37%)**, Mock **86.06%**. CLI mặc định nạp bundle mới. Các nhận xét ghi trước đợt bổ sung ở phần dưới mô tả baseline S7_G2 / 45. [So sánh trước/sau](../experiments/selection/README.md) · [Lưới 24 cấu hình](../experiments/extended_states/README.md) · [Giới hạn EM](../experiments/em_iteration_study/README.md) · [Speaker I](../experiments/speaker_I_analysis/ANALYSIS.md).

<!-- extended-bt4 -->

1. `dataset.vocabulary` đọc các đoạn XML Unicode của TextLabels DOCX, chuẩn hóa NFC, giữ nguyên dấu. `discover` ánh xạ hậu tố `01` sang `VC001`. `audit` kiểm kê PCM, định dạng, checksum, mẫu thiếu và trùng.
2. `preprocessing.segment` trừ trung bình toàn WAV. STE là trung bình bình phương sau Hamming 480 mẫu, hop 160. Các khung có STE > mean(E)/2 xác định mốc đầu/cuối. Giữ **toàn bộ** khoảng giữa mốc, kể cả các khung dưới ngưỡng, cộng 100 ms hai đầu rồi giới hạn theo WAV. RMS đo trên vùng giữ. WAV quá ngắn hoặc im lặng hoàn toàn được báo lỗi. WAV ngoài 16 kHz được resample polyphase; dữ liệu Train thực tế không cần bước này.
3. Frame 400 mẫu, hop 160. FFT thực 512 điểm cho 257 bin, bước bin 31,25 Hz. Power = |FFT|²/512. Mel bank 26 × 257 theo Slaney. Sau phép chiếu, lấy 10 log10 với sàn 1e−10, rồi DCT-II trực chuẩn, chọn c0–c12. Delta hồi quy dùng ±2 frame, tương đương ±20 ms giữa các tâm. Delta-Delta áp dụng lần nữa. Cạnh chuỗi lặp frame biên của chính WAV. Output T × 39.
4. `hmm_model.fit_one` chia đều từng trình tự theo số state để khởi tạo. Quan sát của cùng pha từ nhiều speaker được gom lại. Các mixture ban đầu là các nhóm đều theo phép chiếu lên hướng phương sai lớn nhất sau chuẩn hóa theo độ lệch chuẩn của lớp. Variance ban đầu có sàn tương đối. EM dùng regularization như BT3, nhận lengths khi ghép chuỗi. Vector bắt đầu tập trung ở state 1. Mỗi state được lặp hoặc tiến đúng một bước, state cuối tự lặp. Score chuỗi lấy tổng theo mọi state kết thúc hợp lệ.
5. `training.train` cache MFCC theo checksum dữ liệu, cấu hình và mã pipeline. GroupKFold đưa mọi WAV cùng speaker vào một fold. Không có scaler xuyên WAV. Lưới cố định 39 chiều. Tiêu chí theo thứ tự là đủ năm fold, OOF accuracy, ít tham số, ít fit ngoài trạng thái hội tụ, SD fold nhỏ.
6. `recognition.scores` tính Gaussian diagonal, logsumexp theo mixture, sau đó Forward qua state. Viterbi dùng max theo đường đi và truy ngược, phục vụ trực quan hóa. Chênh lệch hai score chỉ là margin thô. Bundle NPZ mang thứ tự mã, config và băm pipeline, nạp với allow_pickle=False.
7. Với 39 chiều, mỗi Gaussian có 39 mean và 39 diagonal variance. Full covariance cần 780 hệ số covariance đối xứng, thêm 741 so với diagonal. Số tham số tự do mỗi từ là 78SM + S(M−1) + S−1. S là state, M là mixture. State tiềm ẩn không mang nhãn âm vị.
