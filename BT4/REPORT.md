# Báo cáo BT4 · Nhận dạng 52 mục từ vựng độc lập người nói

Pipeline xử lý 16 kHz, loại DC, phát hiện vùng từ bằng STE, giữ vùng liên tục có đệm, chuẩn hóa RMS, chia frame 25 ms / 10 ms, nhân Hamming, FFT 512, 26 băng Mel Slaney, log, DCT-II, Delta và Delta-Delta. Mỗi WAV đi vào GMM-HMM dưới dạng chuỗi T × 39. Mô hình left-to-right diagonal được fit bằng EM. Nhận dạng dùng Forward, giải thích đường state dùng Viterbi.

1. [Kiểm kê bộ Train và nhãn](analysis/DATASET_SUMMARY.md)
2. [Cách triển khai từng bước](analysis/IMPLEMENTATION_DETAILS.md)
3. [Lưới, kết quả và mô hình cuối](analysis/EXPERIMENT_RESULTS.md)
4. [Giải thích biểu đồ và giới hạn](analysis/EXPERIMENT_ANALYSIS.md)
5. [Đối chiếu đề bài](analysis/LECTURER_REQUIREMENTS_CHECKLIST.md)
6. [Lệnh Test và Mock](QUICK_TEST.md)

[Canvas Excalidraw](BT4_Experiments.excalidraw) chứa hình thật theo thứ tự pipeline. [Danh mục sản phẩm](analysis/ARTIFACT_INDEX.md) dẫn đến số liệu, mô hình và ảnh nguồn.
