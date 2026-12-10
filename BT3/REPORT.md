# Từ phổ FFT đến MFCC và HMM trên dữ liệu BT3

> **Phiên bản hiện hành** dùng frame 25 ms (400 mẫu), hop 10 ms (160 mẫu), overlap 60%. Mô hình được chọn trên 7 fold Train là MFCC+Delta 26 chiều, 4 state, 1 Gaussian/state. Kết quả CV 124/140 (88,57%) và Test 58/70 (82,86%). Test đã được sử dụng trước đó. Xem [đối chứng framing](experiments/framing_comparison/README.md), gồm khóa, mô hình, CSV, đồ thị và cách tái lập baseline. Các số liệu 10 ms / 2,5 ms bên dưới mô tả phiên bản lịch sử.

Trên bộ Test 70 WAV đã dùng ở BT1, FFT đạt **64/70 (91,43%)**, MFCC + Mean đạt **62/70 (88,57%)**, và HMM được chọn bằng Train đạt **63/70 (90,00%)**. HMM chọn 13 chiều, 4 trạng thái, 1 Gaussian mỗi trạng thái. Kết quả đo trên tập WAV hiện có. [Bảng tổng hợp](results/summary.csv) · [Đồ thị](outputs/07_summary/01_accuracy_summary.png)

## 0. Audit và tái lập BT1

Nguồn kế thừa là BT1 tại Git revision ghi trong [BT1_REVISION](src/BT1_REVISION). BT3 sao chép các hàm xử lý và chạy độc lập bằng dữ liệu chung. Đề mô tả 105/105 WAV và 21 người mỗi tập. Bản đang có trong workspace chứa 140 WAV/28 người Train và 70 WAV/14 người Test. Mỗi người có đủ năm nguyên âm. Mã người nói và băm PCM giữa hai tập rời nhau.

Tệp đầu vào PCM16 mono 16 kHz. Trừ DC, tính năng lượng ngắn hạn trên cửa sổ Hamming 480 mẫu với bước 160 và ngưỡng T = mean(E)/2. Giữ 1/3 giữa, chuẩn hóa RMS trên đoạn giữ lại, chia khung 160 mẫu với bước 40, nhân Hamming rồi FFT. BT1 trung bình độ lớn FFT hai phía để có một vector mỗi WAV. Centroid là trung bình các WAV cùng nhãn. Tham số 10/2,5 ms và ba NFFT được giữ nguyên. Bản tái lập dùng cùng cách chọn nhãn Euclidean. [Hình audit](outputs/00_baseline_bt1) · [LOSO lịch sử tái lập](results/bt1_loso_reproduction.csv) · [Nhãn dự đoán](results/test_predictions.csv)

| NFFT / số chiều | LOSO lịch sử | CV 7 fold chung | Test | Đặc trưng (ms) | So khớp (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 128/140 | 90,00% | 64/70 | 7,14 | 0,22 |
| 1024 | 128/140 | 90,00% | 64/70 | 13,39 | 1,40 |
| 2048 | 128/140 | 90,00% | 64/70 | 27,27 | 1,95 |

Thời gian trích và so khớp là trung vị 7 lượt, tính trên toàn bộ 70 WAV đã đọc và phân đoạn. Thời gian phân đoạn đo riêng trong thống kê dữ liệu. Các lượt gom đặc trưng từ đầu theo từng phương pháp. Thời gian fit của lưới là tổng thời gian đo fit của 7 fold, chịu ảnh hưởng của các worker chạy song song. [Thống kê dữ liệu](results/dataset.json) · [Accuracy từng nguyên âm](results/accuracy_by_class.csv) · [Ma trận tất cả phương pháp](results/confusion.csv)

## 1. FFT → MFCC

Cả A và B dùng cùng WAV, pre-processing, 10/2,5 ms, Mean và Euclidean. MFCC dùng một phía FFT 512 để tính P = |FFT|²/512, nhân 26 tam giác Mel Slaney đã chuẩn hóa diện tích, lấy 10 log10(max(P_mel, 10⁻¹⁰)) rồi DCT-II trực chuẩn, giữ c0–c12. Sau DCT của phổ log đã gộp theo dải, vector còn thể hiện đường bao thô và ít chi tiết từng bin. Không thêm pre-emphasis, log-energy thay thế c0, đệm frame hay CMVN cho riêng B. Các lựa chọn 26 lọc, c0–c12 và thang Slaney là cấu hình cố định của thực nghiệm BT3. [Chuỗi hình MFCC](outputs/01_fft_to_mfcc) · [Tài liệu CMU, slide 16–49](<../../Tai lieu tham khao/Spectrogram-Cepstrum-and Mel-Frequency Analysis_CMU.pdf>) · [Davis và Mermelstein](https://courses.physics.illinois.edu/ece417/fa2017/davis80.pdf)

Dùng PCA riêng cho FFT và MFCC trên toàn Train để xem phân bố khi chiếu xuống hai chiều. Mọi phép phân loại và so khoảng cách dùng vector đầy đủ. Kiểm tra cao độ bằng tự tương quan chuẩn hóa trên 50 ms quanh tâm, lược bỏ ước lượng dưới ngưỡng tương quan 0,65. Với từng nguyên âm, so độ chênh F0 giữa các cặp người nói với khoảng cách hai vector. Các cặp dùng chung bản ghi, nên hệ số Spearman là mô tả thăm dò, chưa tách được ảnh hưởng riêng của F0 hay kênh thu. [PCA](outputs/01_fft_to_mfcc/11_pca_fft_mfcc.png) · [Từng cặp và thống kê](results/pitch_association.csv) · [Đồ thị F0](outputs/01_fft_to_mfcc/12_f0_pair_distances.png)

- /a/ có Spearman FFT 0,56, MFCC 0,04. Accuracy Test từ 92,86% thành 92,86%.
- /e/ có Spearman FFT 0,37, MFCC 0,16. Accuracy Test từ 92,86% thành 85,71%.
- /i/ có Spearman FFT 0,42, MFCC 0,34. Accuracy Test từ 78,57% thành 92,86%.
- /o/ có Spearman FFT 0,46, MFCC -0,01. Accuracy Test từ 92,86% thành 85,71%.
- /u/ có Spearman FFT 0,51, MFCC -0,03. Accuracy Test từ 100,00% thành 85,71%.

Trung vị Spearman qua năm nguyên âm là 0,46 đối với FFT và 0,04 đối với MFCC. Hệ số từng nguyên âm cho biết mức nhạy quan sát được trong dữ liệu này. Sự khác nhau giữa các nguyên âm giới hạn việc quy kết toàn bộ thay đổi accuracy cho cao độ.

## 2–3. Giữ chuỗi và chấm log-likelihood

Từ B sang C1, chuỗi MFCC giữ nguyên, còn Mean + Euclidean được thay bằng HMM + Forward log-likelihood. Với WAV ví dụ, đảo thứ tự các khung cho đúng cùng vector trung bình đến sai số máy. Log-likelihood HMM của chuỗi gốc và chuỗi đảo được tính trực tiếp và ghi trên hình. Đối chứng này giữ nguyên tập điểm quan sát, chỉ đổi thứ tự, nên nó cho thấy dạng thông tin mà Mean không thể thể hiện trong trường hợp này. Kết quả phân loại chung B/C1 đo đồng thời đổi mô hình và cách chấm. [Chuỗi đảo và Mean](outputs/02_mean_to_hmm/03_order_counterfactual.png) · [Năm điểm của cùng WAV Test](results/example_scores.csv)

Mỗi lớp có một HMM; observation là một vector của mỗi khung. Hidden state mô tả các pha mà HMM học được, chưa có nhãn ngữ âm gán tay. π khởi đầu cố định ở state 1, ma trận A cho tự lặp hoặc chuyển sang state tiếp theo, state cuối hấp thụ, và Forward cộng xác suất các đường trạng thái kết thúc ở bất kỳ state. Gaussian emission dùng trung bình và covariance đường chéo, có thể là hỗn hợp nhiều Gaussian. Viterbi trả đường trạng thái có log-xác suất chung cao nhất. Forward cộng các đường có thể để lấy log P(O | model). Khi đặt cạnh khoảng cách Euclidean, hai trục giữ đơn vị riêng. Log-likelihood có thể âm và được so giữa năm mô hình trên cùng một chuỗi.

Baum–Welch/EM dùng thống kê kỳ vọng theo từng chuỗi. Mã truyền lengths cho từng file khi ghép để tránh chuyển trạng thái giữa hai WAV. Khởi tạo Gaussian bằng cách chia theo vị trí tương đối của khung rồi chia hỗn hợp theo trục biến thiên lớn trong mỗi pha. Prior chuyển trạng thái, trọng số và variance giúp hạn chế lớp/hỗn hợp biến mất hoặc covariance quá nhỏ. Giữ 45 vòng tối đa và dừng khi mức cải thiện không vượt 0,05. Mã ghi riêng lượt chạm trần, lượt log-likelihood giảm và lỗi số, vì cờ hội tụ mặc định của thư viện gồm các trường hợp dừng do hết vòng hoặc giảm. [Topology, emission và Viterbi](outputs/02_mean_to_hmm) · [EM từng fold](results/validation_em.json) · [CITA 2017, mục 2 và 4](<../../Tai lieu tham khao/Paper_2017_CITA_Hoa_ĐiềuKhiểnBằngGiọngNói.pdf>) · [Rabiner (1989)](https://www.ee.columbia.edu/~dpwe/e6820/papers/Rabiner89-hmm.pdf)

- A → B đổi 6 nhãn Test, gồm 2 sai → đúng và 4 đúng → sai.
- B → C1 đổi 6 nhãn Test, gồm 4 sai → đúng và 1 đúng → sai.
- C1 → C2 đổi 8 nhãn Test, gồm 1 sai → đúng và 5 đúng → sai.
- C2 → C3 đổi 3 nhãn Test, gồm 3 sai → đúng và 0 đúng → sai.
- A → D đổi 3 nhãn Test, gồm 1 sai → đúng và 2 đúng → sai.

Danh sách đầy đủ có cả các trường hợp sai → sai. [Những file đổi dự đoán](results/changed_predictions.csv) · [Lỗi B](results/errors_B.csv) · [Lỗi C1](results/errors_C1.csv)

## 4. Delta và Delta-Delta

Delta dùng hồi quy ±2 khung theo trục thời gian, lặp mẫu biên trong phạm vi của từng WAV. Delta-Delta áp dụng cùng phép tính lên Delta. C1, C2 và C3 giữ cùng 3 trạng thái và 1 Gaussian. C2 so với C1 thay đổi -1,43 điểm % CV và -5,71 điểm % Test. C3 so với C2 thay đổi +0,00 điểm % CV và +4,29 điểm % Test. Đây là tác động quan sát với cửa sổ ngắn và vùng ổn định, nơi nhiều khung dùng chung mẫu. [Heatmap 13/26/39 chiều và ma trận](outputs/04_delta_delta_delta)

## 5. Lưới chỉ trên Train

Chia 28 người thành 7 fold, mỗi fold validation có 4 người và 20 WAV. Cùng một ánh xạ dùng cho A, B và toàn lưới. Bộ Test chỉ được mở ở tiến trình đánh giá sau khi có tệp khóa và xác minh chữ ký Train. Xếp theo trung bình accuracy; nếu hòa, ưu tiên ít tham số, nhiều lượt hội tụ hơn, rồi độ lệch chuẩn nhỏ hơn. SD mô tả độ dao động giữa các fold. Kết quả CV của D dùng cùng fold để chọn cấu hình và báo cáo điểm, nên có thể lạc quan. [Khóa cấu hình](results/locked.json) · [Ánh xạ người nói](results/folds.csv) · [27 cấu hình](results/hmm_grid.csv) · [Chẩn đoán fold](results/hmm_folds.csv)

- Chiều · trung bình trên các tổ hợp còn lại: 13 → 87,78%, 26 → 87,14%, 39 → 86,90%.
- Trạng thái · trung bình trên các tổ hợp còn lại: 3 → 86,83%, 4 → 87,78%, 5 → 87,22%.
- Gaussian/trạng thái · trung bình trên các tổ hợp còn lại: 1 → 88,17%, 2 → 86,83%, 3 → 86,83%.

Lưới có 813 lượt fit hội tụ theo ngưỡng thực nghiệm, 25 chạm giới hạn vòng, 107 có bước cuối giảm, 0 cảnh báo số và 0 lượt mô hình thuộc các fold thất bại. Các cấu hình đồng hạng cao nhất gồm M13_S4_G1, M26_S4_G1, M13_S3_G3, M13_S5_G2. Khóa **M13_S4_G1** đạt 89,29%, SD 3,19%. Thay đổi số state hoặc Gaussian không bảo đảm tăng độ chính xác. [Heatmap và thứ hạng](outputs/05_hmm_hyperparameter_tuning)

## 6–7. Re-train, Test và kết luận

| Thí nghiệm | Đặc trưng | Đại diện / điểm số | CV | Test | Số tham số của 5 lớp |
| --- | --- | --- | ---: | ---: | ---: |
| A | FFT 512 | Mean / Euclidean | 90,00% | 91,43% | 2560 |
| B | MFCC 13 | Mean / Euclidean | 87,86% | 88,57% | 65 |
| C1 | MFCC 13 | HMM / Forward log-likelihood | 88,57% | 92,86% | 400 |
| C2 | MFCC + Δ | HMM / Forward log-likelihood | 87,14% | 87,14% | 790 |
| C3 | MFCC + Δ + ΔΔ | HMM / Forward log-likelihood | 87,14% | 91,43% | 1180 |
| D | 13 chiều, 4 state, 1 mixture | HMM / Forward log-likelihood | 89,29% | 90,00% | 535 |

D được huấn luyện lại trên đủ 140 WAV Train. Nhầm lẫn nhiều nhất ở D là **/e/ → /a/ (2 WAV), /i/ → /u/ (2 WAV)**. Trạng thái EM sau re-train theo /a e i o u/ lần lượt là converged, converged, decrease, converged, decrease. Kết quả trên Test ở đây cao nhất là **92,86%**, với C1. Việc giữ cấu hình D dựa trên CV đã khóa. [Test từng file](results/test_predictions.csv) · [Ma trận D](outputs/06_final_test/01_selected_confusion.png) · [Hội tụ D](outputs/06_final_test/03_final_em.png)

Tách riêng hai mục tiêu khi dùng kết quả. Nếu tiêu chí là tái lập kết quả Test của bài trước, A là mốc kiểm chứng 512 chiều với phép so khớp đơn giản. Nếu tiêu chí là hoàn thành phép nghiên cứu BT3, D là cấu hình HMM đã chọn trên Train, dùng vector 13 chiều và 535 tham số tự do của 5 lớp. B có biểu diễn và mẫu tham chiếu nhỏ nhất với 65 tham số, đổi lại Test thấp hơn A 2.86 điểm %. Từ B sang C1 là bước tăng +4,29 điểm % Test, còn từ C1 sang C2 là bước giảm -5,71 điểm %. A đạt 91,43% bằng cơ chế so khớp đơn giản, với 0,22 ms cho 70 WAV sau trích xuất. C1 đạt 92,86% với 98,69 ms và cần train HMM. Bảng chi phí cho phép đặt các con số này cạnh độ chính xác. [So sánh thời gian, kích thước và độ phức tạp](outputs/07_summary/04_runtime_dimensions_complexity.png)

**Giới hạn.** Tập Test đã được dùng nhiều lần ở BT1. Kích thước bộ mẫu nhỏ, chỉ một WAV mỗi lớp cho mỗi speaker, nên không tách hoàn toàn cao độ, phát âm và điều kiện thu. Với HMM, lưới giữ topology và diagonal covariance cố định. Lợi thế thứ tự ở ví dụ đảo không đảm bảo nhận dạng tốt hơn. Chưa đánh giá BT2 K-means và chưa chọn siêu tham số sau khi xem Test.

## Tài liệu và tái lập

- [Đề cuối kỳ của giảng viên](<../../K23KTMT_Yêu cầu bài thi CK_Phân tích phổ và nhận dạng tiếng nói.docx>), các mục Bài 1–3.
- [Chapter 6, tài liệu giảng viên](<../../Tai lieu tham khao/Chapter6_SPEECH SIGNAL PROCESSING_NKDuy.pdf>), phần Voiced/Unvoiced/Silence. [Lab miền thời gian](<../../Tai lieu tham khao/Hands-on lab on Speech Processing-Time-domain processing_2021.pdf>), phần energy segmentation.
- [Kishore Prahallad, CMU](<../../Tai lieu tham khao/Spectrogram-Cepstrum-and Mel-Frequency Analysis_CMU.pdf>), slide 16–49. [CITA 2021 của NKDuy và cộng sự](<../../Tai lieu tham khao/CITA_SoSanhPhuongPhapDuongBaoPhovaPhuongPhapAnhPhoTrongTimKiemAmNhac_NKDuy_2021.pdf>), phần 2–3 về đường bao và so khớp.
- [CITA 2017 của Lê Vũ Công Hòa và cộng sự](<../../Tai lieu tham khao/Paper_2017_CITA_Hoa_ĐiềuKhiểnBằngGiọngNói.pdf>), phần HMM và MFCC động. Đề đề cập mã Python trên slide học phần. Chưa tìm thấy tệp mã HMM riêng trong tài liệu và gói dữ liệu cục bộ đã kiểm tra, nên dùng lớp GMMHMM của hmmlearn.
- [README và hướng dẫn chạy](README.md) · [Excalidraw tự chứa ảnh](BT3_Experiments.excalidraw) · [Danh mục ảnh nhúng](results/excalidraw_manifest.json)
