# Kết quả thực nghiệm BT4

<!-- extended-bt4 -->

> Phiên bản bổ sung chọn **S9_G1, tối đa 45 vòng EM**, OOF **867/1.040 (83.37%)**, Mock **86.06%**. CLI mặc định nạp bundle mới. Các nhận xét ghi trước đợt bổ sung ở phần dưới mô tả baseline S7_G2 / 45. [So sánh trước/sau](../experiments/selection/README.md) · [Lưới 24 cấu hình](../experiments/extended_states/README.md) · [Giới hạn EM](../experiments/em_iteration_study/README.md) · [Speaker I](../experiments/speaker_I_analysis/ANALYSIS.md).

<!-- extended-bt4 -->

## Quyết định từ Train

Cross-validation đủ **15 tổ hợp** và **75 lượt cấu hình–fold**. Baseline 5×1 đạt **829/1040 (79.71%)**. Cao nhất là **7 state × 2 Gaussian/state**, **864/1040 (83.08%)**. Độ lệch chuẩn giữa các fold là 10.12 điểm phần trăm. Kết quả theo fold gồm fold 1 175/208, fold 2 132/208, fold 3 185/208, fold 4 181/208, fold 5 191/208.

| State | Gaussian/state | Đúng/Tổng OOF | Accuracy | SD (đpt) | Tham số | Tổng thời gian fit các fold (s) | Tổng thời gian chấm các fold (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 7 | 2 | 864/1040 | 83.08% | 10.12 | 57460 | 494.72 | 5.432 |
| 6 | 2 | 857/1040 | 82.40% | 9.95 | 49244 | 425.39 | 5.065 |
| 5 | 2 | 854/1040 | 82.12% | 9.50 | 41028 | 375.01 | 4.851 |
| 3 | 3 | 848/1040 | 81.54% | 9.76 | 36920 | 285.00 | 3.508 |
| 4 | 3 | 848/1040 | 81.54% | 9.36 | 49244 | 476.76 | 5.221 |
| 6 | 3 | 844/1040 | 81.15% | 10.86 | 73892 | 698.60 | 8.880 |
| 6 | 1 | 842/1040 | 80.96% | 9.51 | 24596 | 189.02 | 2.241 |
| 5 | 3 | 842/1040 | 80.96% | 9.51 | 61568 | 608.97 | 7.469 |
| 7 | 1 | 841/1040 | 80.87% | 10.83 | 28704 | 282.64 | 3.324 |
| 7 | 3 | 838/1040 | 80.58% | 9.52 | 86216 | 784.51 | 9.551 |
| 4 | 2 | 834/1040 | 80.19% | 10.70 | 32812 | 253.14 | 2.957 |
| 5 | 1 | 829/1040 | 79.71% | 10.28 | 20488 | 114.25 | 1.433 |
| 3 | 2 | 828/1040 | 79.62% | 9.20 | 24596 | 140.40 | 2.074 |
| 3 | 1 | 732/1040 | 70.38% | 10.89 | 12272 | 81.86 | 1.331 |
| 4 | 1 | 725/1040 | 69.71% | 8.68 | 16380 | 139.63 | 1.927 |

## Refit và diễn tập

- Fit 52 mô hình trên **1040 WAV**, **46355 frame**. Trích xuất đặc trưng khoảng **1.44 s**, refit mất **122.07 s**. Cả 52 mô hình có lịch sử EM. Trạng thái cuối gồm converged 40, max_iter 11, decrease 1. Số vòng EM dao động 16–45.
- Qua toàn lưới, nhóm mixture nhỏ nhất khi khởi tạo có ít nhất 22 frame. Đây là số quan sát gom ở cấp từ và phase trước EM, tương quan giữa frame có thể làm số quan sát hiệu dụng thấp hơn.
- Mock CLI dùng model fit ngoài fold 1 đạt **175/208 (84.13%)**. Trích xuất 1.72 s và chấm 1.47 s. Chương trình xuất đủ 52 score cho từng WAV. Đây là Validation diễn tập, mô hình cuối dùng toàn bộ Train.
- Ví dụ lỗi Mock **J/J02.wav**, nhãn thật “Về”, dự đoán “Hủy”, margin hai score đầu **69.44**. Hai score rất khác nhau hoặc gần nhau đều chưa tương ứng với xác suất tin cậy. Đối chiếu [Forward](../outputs/05_decoding/forward.svg) và [waveform/MFCC](../outputs/07_validation/mock_error_detail.svg).
- Test chính thức chờ dữ liệu giảng viên.

## Phân bố lỗi

Các cặp nhầm thường gặp có hướng gồm **Kế → Về (3), Năm → Ngừng (3), To → O (3), Về → Hủy (2)**. Từ khó nhất trong bản xếp hạng là “Tới” (13/20); cao nhất là “Thổ địa” (20/20). Speaker thấp nhất là I (10/52), cao nhất là T (52/52). Các nhóm đồng hạng vẫn có đầy đủ trong CSV.

Sai số trên các nhóm chưa thấy khi fit cho thấy kết quả phụ thuộc nhóm người nói. Dữ liệu chưa đủ để quy nguyên nhân cho giọng vùng miền, thiết bị hoặc cách phát âm riêng. Dùng [bảng từng từ](../results/validation_accuracy_by_word.csv), [bảng từng speaker](../results/validation_accuracy_by_speaker.csv) và [phân tích hình](EXPERIMENT_ANALYSIS.md) để kiểm tra từng nhận xét.
