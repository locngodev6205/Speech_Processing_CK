# BT3 · Lý thuyết và kết quả

## 1. Baseline và phương án PA2

| Phương án | Điểm thay đổi |
|---|---|
| Baseline | Tính MFCC và delta ở ⅓ giữa vùng giữ lại sau STE. |
| PA1 | Giữ vùng ⅓ giữa, bỏ c₀ tĩnh và giữ Δc₀. Còn 25 chiều gồm 12 hệ số tĩnh và 13 delta. |
| **PA2 · bản chọn** | Giữ nguyên biên STE và dùng **toàn vùng giữ lại sau STE** để tính MFCC và delta. |
| PA3 | Giữ vùng ⅓ giữa, thêm một lượt căn chỉnh Viterbi trên train để khởi tạo Gaussian. |

Baseline và PA2 dùng **26 chiều mỗi khung** gồm 13 MFCC và 13 delta, **3 trạng thái HMM** và **1 Gaussian hiệp phương sai đường chéo mỗi trạng thái**. Mỗi nguyên âm có một HMM riêng. [BT3.ipynb](BT3.ipynb) quét 27 cấu hình trên baseline dùng ⅓ giữa vùng giữ lại sau STE. Cấu hình 26–3–1 đứng đầu lưới baseline đã thử. Hòa số WAV đúng thì ưu tiên D nhỏ hơn, tiếp đến ít trạng thái hơn và ít Gaussian hơn. Vòng 2 dùng cùng cấu hình cho baseline và PA2 để đối chiếu vùng đầu vào. PA1 dùng 25 chiều đặc trưng riêng và giữ 3 trạng thái, 1 Gaussian mỗi trạng thái. Kết quả PA1 áp dụng cho biến thể bỏ c₀ tĩnh và giữ Δc₀. Hai vòng chọn trước khi đọc WAV test.

## 2. Phân đoạn và đặc trưng

Ở 16 kHz, khung dài 400 mẫu (25 ms) và dịch 160 mẫu (10 ms). STE của khung là tổng bình phương các mẫu. Chuyển STE sang dB, dùng ngưỡng Otsu fit trên phần fit của từng fold và áp dụng cho cả fit lẫn validation. Nối các khoảng hở dưới 300 ms, đo từ cuối khung đạt ngưỡng đến đầu khung đạt ngưỡng tiếp theo, rồi lấy đoạn hoạt động dài nhất. Toàn vùng giữ lại sau STE có thể chứa các khung dưới ngưỡng ở vùng được nối. Hai vạch đứt trên waveform biểu diễn biên do STE chọn. Chưa có mốc gán tay hoặc tham chiếu độc lập để đo sai số biên.

Áp cửa sổ Hamming và đệm 0 cho FFT 512 điểm, lấy phổ công suất một phía, chiếu qua 26 lọc Mel tam giác rồi lấy log tự nhiên có sàn. DCT-II trực chuẩn giữ c₀–c₁₂. Delta tính từ biến thiên theo thời gian qua hai khung mỗi phía, với giá trị biên lặp lại trong từng WAV. Tính delta riêng trong từng WAV. Fit thống kê chuẩn Z từ phần fit rồi dùng cùng thống kê cho validation. Sau khi khóa phương án, fit lại ngưỡng STE, thống kê Z và từng HMM trên toàn bộ train để dùng cho WAV mới. Đầu vào HMM baseline và PA2 là ma trận **T × 26**, với **T** là số khung của WAV. PA1 dùng **T × 25**.

Kiểm kê trên WAV thật cho kết quả **0 vùng dưới 400 mẫu**, với vùng ngắn nhất 1.040 mẫu. Nếu vùng ngắn hơn 400 mẫu, code tạo một khung và áp Hamming theo số mẫu thực, sau đó đệm 0 khi tính FFT 512. Chuỗi một khung có Δ và ΔΔ bằng 0 theo quy tắc lặp biên. Các trường hợp 399, 400, 401 và 560 mẫu đã được kiểm tra bằng tín hiệu tổng hợp. [Kiểm kê WAV](output/csv/mfcc_region_audit.csv) · [Kiểm thử biên](output/csv/mfcc_frame_edge_checks.csv)

## 3. Học và giải mã HMM

HMM có hướng trái–phải và bắt đầu ở S1. Tại mỗi khung, đường trạng thái có thể ở lại hoặc tiến một trạng thái. Chuỗi được phép kết thúc ở bất kỳ trạng thái nào. S1–S3 là trạng thái ẩn học từ chuỗi. Baum–Welch dùng kỳ vọng trạng thái và chuyển tiếp để cập nhật mô hình. Khi log-likelihood giảm quá dung sai bảo toàn, phục hồi tham số hợp lệ liền trước. Mỗi WAV giữ độ dài riêng để mô hình tính chuyển tiếp trong phạm vi một chuỗi.

**Forward** tính log-likelihood của toàn chuỗi dưới từng HMM. Mô hình chọn nhãn có điểm lớn nhất. **Viterbi** giải mã đường trạng thái tốt nhất trong HMM của nhãn đã dự đoán. Đối chiếu nhãn dự đoán với nhãn thật để tính accuracy và ma trận nhầm lẫn. Công thức MFCC, Forward và Viterbi có ở các bước tương ứng trong notebook.

## 4. Kết quả bản chọn

PA2 đạt **126/140 (90,00%)** qua 5 fold validation tách theo người nói và **68/70 (97,14%)** trên bộ test đã dùng, với 2 sai và 0 lỗi xử lý. Bộ chạy thật có 28 người train, 14 người test và WAV 16 kHz. Bộ 105/105 theo đề chưa được xác nhận. Baseline đạt 120/140 trên validation và 61/70 trên test. Trên validation, PA2 sửa đúng 11 WAV và sai thêm 5, tăng ròng 6 WAV đúng, trong đó fold 5 tăng 5. Trên test, PA2 sửa đúng 8 và sai thêm 1.

Trung vị độ dài là 10 khung với baseline và 34 khung với PA2. **Trạng thái cuối Viterbi trong HMM của nhãn dự đoán, tính riêng cho từng phương án.** Số đường kết ở S3 là 37 với baseline và 139 với PA2. Cùng một WAV có thể được hai phương án giải mã bằng HMM của hai nhãn thắng khác nhau, đồng thời độ dài chuỗi có thể khác. Đây là thống kê mô tả. Để khảo sát riêng ảnh hưởng của vùng đầu vào, có thể đưa cả hai chuỗi qua cùng một HMM cố định với cùng chuẩn Z. Phép đối chứng này chưa chạy. Chẩn đoán xáo cả vector 26 chiều trong từng WAV sau khi tính delta và chuẩn Z cho 124/140, so với 126/140 ở đúng thứ tự. Kết quả này đo độ nhạy với thứ tự của mô hình PA2 đã fit. Để xác định nguyên nhân của toàn bộ mức cải thiện cần thêm đối chứng.

Các hình của hai ca test biểu diễn điểm Forward theo nat/khung và so thứ hạng trong từng phương án. CSV lưu cả tổng điểm Forward và số khung. Bộ kiểm tra giả lập liệt kê 7 đường hợp lệ, xác nhận posterior và điểm Forward, Viterbi. Kiểm tra rollback xác nhận phục hồi đầy đủ tham số sau một bước giảm điểm bị ép.

[Bảng accuracy PA2](output/csv/test_accuracy.csv) · [Ma trận test](output/picture/11_confusion.png) · [Notebook và bảng đối chứng](BT3.ipynb)

## 5. Tài liệu tham khảo

- [Đề Bài 3](https://docs.google.com/document/d/1_8gTg2odT3VKNFKm1GCjicfSIuFhvuGn/edit) · [Slide HMM của TS. Ninh Khánh Duy](https://drive.google.com/file/d/1SV-UtgwHpd_9JP9JCcWCoMXNn8IB-zIW/view)
- [Gales & Young](<references/Gales & Young (2008) — The Application of Hidden Markov Models in Speech Recognition.pdf>) thảo luận chuẩn hóa cepstrum và ảnh hưởng kênh thu.
- [Furui](<references/Furui (1986) — Speaker-Independent Isolated Word Recognition Using Dynamic Features of Speech Spectrum.pdf>) phân tích đặc trưng động. [Hillenbrand & Nearey](<references/Hillenbrand & Nearey (1999).pdf>) nghiên cứu tác động của đường formant lên nhận dạng nguyên âm.
- [Rabiner](<references/Rabiner (1989) — A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition.pdf>), §VI.F, mô tả căn chỉnh trạng thái để khởi tạo mô hình.
