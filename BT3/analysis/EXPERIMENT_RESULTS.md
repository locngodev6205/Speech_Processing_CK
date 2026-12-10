# Kết quả thực nghiệm

> **Phiên bản hiện hành** dùng frame 25 ms (400 mẫu), hop 10 ms (160 mẫu), overlap 60%. Mô hình được chọn trên 7 fold Train là MFCC+Delta 26 chiều, 4 state, 1 Gaussian/state. Kết quả CV 124/140 (88,57%) và Test 58/70 (82,86%). Test đã được sử dụng trước đó. Xem [đối chứng framing](../experiments/framing_comparison/README.md), gồm khóa, mô hình, CSV, đồ thị và cách tái lập baseline. Các số liệu 10 ms / 2,5 ms bên dưới mô tả phiên bản lịch sử.

Train có 140 WAV từ 28 người. CV chia 7 fold tách speaker, mỗi fold 20 WAV. Test có 70 WAV từ 14 người và đã được dùng ở BT1. Mô hình D được re-train trên toàn Train sau khi khóa siêu tham số. [Fold](../results/folds.csv) · [Lưới 27 tổ hợp](../results/hmm_grid.csv) · [Khóa](../results/locked.json)

| Nhánh | CV | Test |
|---|---:|---:|
| FFT 512, Mean | 90,00% | 64/70 |
| MFCC 13, Mean | 87,86% | 62/70 |
| C1, HMM tĩnh 13 | 88,57% | 65/70 |
| C2, HMM 26 | 87,14% | 61/70 |
| C3, HMM 39 | 87,14% | 64/70 |
| D, 13 chiều, 4 trạng thái, 1 Gaussian | 89,29% | 63/70 |

C1 Magnitude và Power cùng đúng 65/70 với phân bố lỗi khác nhau. Đối chứng DCT chỉ dùng Train, với Log-Mel 26, DCT 26 và MFCC 13 lần lượt đạt 129, 127 và 124 trên 140. [Magnitude/Power](../outputs/08_magnitude_vs_power/README.md) · [DCT](../DCT_Study/results/hmm_comparison.csv)

[CSV tổng hợp](../results/summary.csv) · [Ma trận](../results/confusion.csv) · [Nhãn và năm điểm mỗi WAV](../results/test_predictions.csv) · [WAV đổi dự đoán](../results/changed_predictions.csv) · [Log-likelihood EM cuối](../results/final_em.json) · [EM theo fold](../results/validation_em.json). Các dòng có result Sai trong CSV dự đoán liệt kê đầy đủ lỗi.

## Trực quan hóa bổ sung

Tái lập riêng trên Train để thu tham số EM và đọc trạng thái của 4.602 frame. D khớp tham số cuối đã lưu. /i/ và /u/ có bước monitor giảm nhẹ. [Đối chiếu số liệu](../outputs/09_gmm_convergence/replay_verification.json) · [Phân bố Train](../outputs/10_vowel_distributions/README.md)
