# Báo cáo BT4 · Nhận dạng 52 mục từ vựng độc lập người nói

<!-- extended-bt4 -->

> Phiên bản bổ sung chọn **S9_G1, tối đa 45 vòng EM**, OOF **867/1.040 (83.37%)**, Mock **86.06%**. CLI mặc định nạp bundle mới. Các nhận xét ghi trước đợt bổ sung ở phần dưới mô tả baseline S7_G2 / 45. [So sánh trước/sau](experiments/selection/README.md) · [Lưới 24 cấu hình](experiments/extended_states/README.md) · [Giới hạn EM](experiments/em_iteration_study/README.md) · [Speaker I](experiments/speaker_I_analysis/ANALYSIS.md).

<!-- extended-bt4 -->

Pipeline xử lý 16 kHz, loại DC, phát hiện vùng từ bằng STE, giữ vùng liên tục có đệm, chuẩn hóa RMS, chia frame 25 ms / 10 ms, nhân Hamming, FFT 512, 26 băng Mel Slaney, log, DCT-II, Delta và Delta-Delta. Mỗi WAV đi vào GMM-HMM dưới dạng chuỗi T × 39. Mô hình left-to-right diagonal được fit bằng EM. Nhận dạng dùng Forward, giải thích đường state dùng Viterbi.

1. [Kiểm kê bộ Train và nhãn](analysis/DATASET_SUMMARY.md)
2. [Cách triển khai từng bước](analysis/IMPLEMENTATION_DETAILS.md)
3. [Lưới, kết quả và mô hình cuối](analysis/EXPERIMENT_RESULTS.md)
4. [Giải thích biểu đồ và giới hạn](analysis/EXPERIMENT_ANALYSIS.md)
5. [Đối chiếu đề bài](analysis/LECTURER_REQUIREMENTS_CHECKLIST.md)
6. [Lệnh Test và Mock](QUICK_TEST.md)

[Canvas Excalidraw](BT4_Experiments.excalidraw) chứa hình thật theo thứ tự pipeline. [Danh mục sản phẩm](analysis/ARTIFACT_INDEX.md) dẫn đến số liệu, mô hình và ảnh nguồn.
