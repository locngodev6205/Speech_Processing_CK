# BT3 · Lý thuyết và kết quả

## 1. Baseline và phương án PA2

| Phương án | Điểm thay đổi |
|---|---|
| Baseline | Tính MFCC và delta ở ⅓ giữa đoạn nguyên âm do STE tìm được. |
| PA1 | Giữ vùng ⅓ giữa, bỏ c₀ tĩnh và giữ delta c₀. |
| **PA2 · bản chọn** | Giữ nguyên biên STE và dùng **toàn đoạn có tiếng** để tính MFCC và delta. |
| PA3 | Giữ vùng ⅓ giữa, thêm một lượt căn chỉnh Viterbi trên train để khởi tạo Gaussian. |

Baseline và PA2 dùng **26 chiều mỗi khung** gồm 13 MFCC và 13 delta, **3 trạng thái HMM** và **1 Gaussian đường chéo mỗi trạng thái**. Mỗi nguyên âm có một HMM riêng. Notebook đóng gói dùng cấu hình 26–3–1 của [bt3_ablation.ipynb](../bt3_ablation.ipynb) cho cả hai phương án. Cách trình bày hình minh chứng tham khảo [bt3.ipynb](../bt3.ipynb).

## 2. Phân đoạn và đặc trưng

Ở 16 kHz, khung dài 400 mẫu (25 ms) và dịch 160 mẫu (10 ms). STE của khung là tổng bình phương các mẫu. Chuyển STE sang dB, sau đó dùng ngưỡng Otsu fit trên train và nối khoảng lặng nội bộ dưới 300 ms. PA2 lấy các khung trong toàn đoạn giữ lại sau phân đoạn.

Nhân Hamming, đệm 0 đến FFT 512, lấy phổ công suất một phía, chiếu qua 26 lọc Mel tam giác rồi lấy log tự nhiên có sàn. DCT-II trực chuẩn giữ c₀–c₁₂. Delta tính từ biến thiên theo thời gian qua hai khung mỗi phía, với giá trị biên lặp lại trong từng WAV. Chuẩn Z chỉ dùng thống kê từ phần fit. Đầu vào HMM là ma trận **T × 26**, với **T** là số khung của từng WAV.

## 3. Học và giải mã HMM

Topology left-to-right bắt đầu ở S1. Tại mỗi khung, đường trạng thái có thể ở lại hoặc tiến một trạng thái. Chuỗi được phép kết thúc ở bất kỳ trạng thái nào. Baum–Welch dùng kỳ vọng trạng thái và chuyển tiếp để cập nhật mô hình. Khi log-likelihood giảm quá dung sai bảo toàn, phục hồi tham số hợp lệ liền trước. Mỗi WAV giữ độ dài riêng để mô hình tính chuyển tiếp trong phạm vi một chuỗi.

**Forward** tính log-likelihood của toàn chuỗi dưới từng HMM. Mô hình chọn nhãn có điểm lớn nhất. **Viterbi** giải mã một đường trạng thái tốt nhất trong HMM của nhãn đã dự đoán. Công thức MFCC, Forward và Viterbi có ở các bước tương ứng trong notebook.

## 4. Kết quả bản chọn

PA2 đạt **126/140 (90,00%)** qua 5 fold validation tách theo người nói và **68/70 (97,14%)** trên bộ test đã dùng, với 2 sai và 0 lỗi xử lý. Bộ chạy thật có 28 người train, 14 người test và WAV 16 kHz. Bộ 105/105 theo đề chưa được xác nhận. Xem notebook để đối chiếu PA2 với baseline cùng các phương án khác.

[Bảng accuracy PA2](output/csv/test_accuracy.csv) · [Ma trận test](output/picture/11_confusion.png) · [Notebook và bảng đối chứng](BT3.ipynb)

## 5. Tài liệu tham khảo

- [Đề Bài 3](https://docs.google.com/document/d/1_8gTg2odT3VKNFKm1GCjicfSIuFhvuGn/edit) · [Slide HMM của TS. Ninh Khánh Duy](https://drive.google.com/file/d/1SV-UtgwHpd_9JP9JCcWCoMXNn8IB-zIW/view)
- [Gales & Young](<references/Gales & Young (2008) — The Application of Hidden Markov Models in Speech Recognition.pdf>) thảo luận chuẩn hóa cepstrum và ảnh hưởng kênh thu.
- [Furui](<references/Furui (1986) — Speaker-Independent Isolated Word Recognition Using Dynamic Features of Speech Spectrum.pdf>) phân tích đặc trưng động. [Hillenbrand & Nearey](<references/Hillenbrand & Nearey (1999).pdf>) nghiên cứu tác động của đường formant lên nhận dạng nguyên âm.
- [Rabiner](<references/Rabiner (1989) — A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition.pdf>), §VI.F, mô tả căn chỉnh trạng thái để khởi tạo mô hình.
