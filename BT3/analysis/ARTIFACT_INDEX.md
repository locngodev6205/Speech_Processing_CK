# Danh mục sản phẩm của snapshot ngày 10/12/2026

> **Phiên bản hiện hành** dùng frame 25 ms (400 mẫu), hop 10 ms (160 mẫu), overlap 60%. Mô hình được chọn trên 7 fold Train là MFCC+Delta 26 chiều, 4 state, 1 Gaussian/state. Kết quả CV 124/140 (88,57%) và Test 58/70 (82,86%). Test đã được sử dụng trước đó. Xem [đối chứng framing](../experiments/framing_comparison/README.md), gồm khóa, mô hình, CSV, đồ thị và cách tái lập baseline. Các số liệu 10 ms / 2,5 ms bên dưới mô tả phiên bản lịch sử.

| Sản phẩm | Vị trí | Nguồn và mục đích |
|---|---|---|
| Hướng dẫn và báo cáo | [README](../README.md), [REPORT](../REPORT.md) | Quy trình chạy và diễn giải thực nghiệm |
| Triển khai và notebook | [src](../src), [scripts](../scripts), [notebooks](../notebooks) | Pipeline, công cụ xuất và tám giai đoạn |
| Cấu hình và môi trường | [config](../config.json), [requirements](../requirements.txt), [environment](../results/environment.json) | Tái lập |
| Dự đoán, ma trận và lưới | [results](../results) | run.py, fold, score, EM và diagnostics |
| Tham số đã huấn luyện | [models](../models) | run.py, NPZ |
| Hình toàn bộ BT3 | [outputs](../outputs), [canvas](../BT3_Experiments.excalidraw) | Khảo sát baseline tới HMM và đối chứng phổ |
| Magnitude/Power | [đối chứng phổ](../outputs/08_magnitude_vs_power) | compare_mel_input.py, CSV, biểu đồ và NPZ |
| DCT và PCA | [DCT Study](../DCT_Study), [notebook](../DCT_Study/DCT_Visualization.ipynb) | Giải thích 26 hệ số và đối chứng HMM |
| Đề và dữ liệu | [tổng quan](PROJECT_OVERVIEW.md), [dataset](DATASET_SUMMARY.md) | Mô tả dữ liệu và tài liệu tham chiếu |

## Trực quan hóa bổ sung

Bổ sung [hội tụ Gaussian EM](../outputs/09_gmm_convergence), [phân bố nguyên âm](../outputs/10_vowel_distributions), [script](../scripts/lecturer_visuals.py), [checklist](LECTURER_REQUIREMENTS_CHECKLIST.md) và [khối README nộp bài](SUBMISSION_README_HEADER.md).

## Trình chiếu và bảo vệ

[PowerPoint](../presentation/BT3_PRESENTATION.pptx) · [PDF](../presentation/BT3_PRESENTATION.pdf) · [Hướng dẫn từng slide](../presentation/BT3_PRESENTATION_GUIDE.md) · [Preview](../presentation/previews) · [Tệp dựng](../presentation/source). Các slide dùng số liệu và biểu đồ BT3 đã lưu.
