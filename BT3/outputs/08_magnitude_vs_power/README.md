# Đối chứng C1 · phổ biên độ và phổ công suất


> Đối chứng này sử dụng framing lịch sử 10 ms / 2,5 ms.
Bài CITA 2021 mô tả áp dụng dãy bộ lọc Mel lên phổ biên độ FFT rồi lấy log cơ số 10 và DCT. Thực nghiệm ở đây lấy đúng lựa chọn **đầu vào Mel** đó để kiểm tra trong BT3. [CITA 2021, mục 2, trang 3 PDF và Hình 2](<../../../../Tai lieu tham khao/CITA_SoSanhPhuongPhapDuongBaoPhovaPhuongPhapAnhPhoTrongTimKiemAmNhac_NKDuy_2021.pdf#page=3>)

| Nhánh | Đầu vào của Mel Filter Bank | CV 7 fold | SD giữa các fold | Test đối chứng |
|---|---|---:|---:|---:|
| C1-Power | `abs(rFFT)² / 512` | 124/140 · 88,57% | 4,40 điểm % | 65/70 · 92,86% |
| C1-Magnitude | `abs(rFFT)` | 125/140 · 89,29% | 4,95 điểm % | 65/70 · 92,86% |

## Các điều kiện chung

Dùng cùng 140 WAV Train và 70 WAV Test, 7 fold theo người nói của BT3 và seed 20261209. Hai nhánh chung DC Removal, phân đoạn năng lượng thích nghi, 1/3 giữa, chuẩn RMS, khung 10 ms, bước 2,5 ms, Hamming và NFFT 512. Cùng 26 lọc tam giác Mel trong dải 0–8 kHz, thang và chuẩn hóa diện tích Slaney. Cùng phép log `10 log10(max(y, 1e-10))` sau tích có trọng số Mel, ref=1, không cắt dải động, DCT-II trực chuẩn và giữ c0–c12. Đại lượng đầu vào log khác đơn vị giữa hai nhánh. Hai nhánh dùng cùng hệ số 10 trước log, kể cả khi đầu vào Mel là biên độ. Năm HMM có 3 trạng thái, 1 Gaussian mỗi trạng thái và covariance đường chéo. Chọn nhãn theo Forward log-likelihood lớn nhất.

Tái lập C1-Power khớp toàn bộ dự đoán CV, dự đoán Test và năm điểm log-likelihood trên từng WAV Test với C1 đã lưu. Cả hai nhánh được cố định và huấn luyện trên Train trước khi mở tập Test đã dùng. [Giao thức](protocol.json) · [Kết quả từng fold](cv_folds.csv) · [Ma trận CV và Test](confusion.csv) · [Dự đoán và điểm số](predictions.csv)

## Cùng một khung cho hai nhánh

Dùng khung **11/21** của `01MDA/a.wav`, bắt đầu tại **515 ms**, dài 10 ms. Tất cả mẫu của khung sau Hamming và tất cả trọng số Mel trùng nhau giữa hai phép tính.

| Hệ số | C1-Power | C1-Magnitude |
|---|---:|---:|
| c0 | −146,11 | −43,61 |
| c1 | 30,30 | 15,90 |
| c2 | −39,90 | −20,90 |
| c3 | −10,19 | −4,49 |

Bình phương biên độ làm các bin lớn có trọng số tương đối cao hơn trước khi bộ lọc Mel gộp các bin. Hệ số c0 chịu ảnh hưởng mạnh của mức log-Mel tổng thể và quy ước chia NFFT của nhánh Power. Các hệ số c1, c2 và c3 cũng đổi, cho thấy chênh lệch giữa hai vector vượt ra ngoài việc dịch mức chung. Giá trị MFCC lớn hơn hay nhỏ hơn tự thân chưa cho biết khả năng nhận dạng. [Đủ 13 hệ số](frame_mfcc.csv) · [Đầu ra Mel trước và sau log](frame_mel.csv) · [Hình vector](06_mfcc_vectors.png)

## Đọc kết quả phân loại

Magnitude đúng thêm **một WAV trên CV** (+0,71 điểm %), toàn bộ mức tăng nằm ở fold 7. Trên Test hai nhánh cùng đúng 65 WAV nhưng khác dự đoán ở bốn file.

| WAV | Nhãn thật | Power | Magnitude |
|---|---|---|---|
| 34MQP/e.wav | /e/ | /a/ | /e/ |
| 35MMQ/a.wav | /a/ | /e/ | /a/ |
| 36MAQ/o.wav | /o/ | /o/ | /a/ |
| 42FQT/i.wav | /i/ | /i/ | /u/ |

Chênh lệch một WAV trên CV và kết quả hòa trên Test chỉ cho thấy hai lựa chọn gây ra các kiểu nhầm khác nhau trong cấu hình đang xét. Bằng chứng này chưa đủ để chọn một loại phổ tốt hơn. Cấu hình BT3 đã khóa trước đó tiếp tục được dùng. [Biểu đồ accuracy](07_accuracy.png) · [Ma trận CV](08_cv_confusion.png) · [Ma trận Test](09_test_confusion.png)

## Chạy lại

Từ BT3, chạy `python scripts/compare_mel_input.py`. Có thể chỉ đường dẫn dữ liệu bằng `--data`. Chương trình cần các kết quả C1 đã lưu trong `results/` để đối chiếu và cần canvas hiện tại để bổ sung ảnh. Báo cáo này dùng số liệu của bộ WAV hiện có.
