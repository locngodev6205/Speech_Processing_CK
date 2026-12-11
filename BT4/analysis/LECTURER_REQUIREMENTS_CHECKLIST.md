# Đối chiếu yêu cầu

<!-- extended-bt4 -->

> Phiên bản bổ sung chọn **S9_G1, tối đa 45 vòng EM**, OOF **867/1.040 (83.37%)**, Mock **86.06%**. CLI mặc định nạp bundle mới. Các nhận xét ghi trước đợt bổ sung ở phần dưới mô tả baseline S7_G2 / 45. [So sánh trước/sau](../experiments/selection/README.md) · [Lưới 24 cấu hình](../experiments/extended_states/README.md) · [Giới hạn EM](../experiments/em_iteration_study/README.md) · [Speaker I](../experiments/speaker_I_analysis/ANALYSIS.md).

<!-- extended-bt4 -->

| Trạng thái | Yêu cầu | Bằng chứng |
|---|---|---|
| PASS | Đọc 20 người × 52 từ, Unicode | [Kiểm tra dữ liệu](../results/dataset_validation.json), [từ vựng](../results/vocabulary.csv) |
| PASS | Chuỗi MFCC 39 chiều, một HMM mỗi từ, lengths | [Các bước trong code](IMPLEMENTATION_DETAILS.md) |
| PARTIAL | Giữ trọn đầu và cuối từ | [Hình và kiểm tra biên cắt](../outputs/01_preprocessing). Chưa có nhãn biên thủ công để xác nhận từng WAV. |
| PASS | CV tách người nói và 15 tổ hợp | [Ánh xạ fold](../results/speaker_folds.csv), [lưới](../results/cv_grid.csv) |
| PASS | Refit 52 từ, lưu và nạp mô hình | [Bundle NPZ](../models/final/words.npz), [khóa](../models/final/locked.json) |
| PASS | Log-likelihood, EM, Gaussian và Viterbi | [EM của mọi từ](../results/final_em.json), [Gaussian](../outputs/03_hmm), [Viterbi](../outputs/05_decoding) |
| PASS | Validation ngoài fold, confusion matrix và Mock Test một lệnh | [OOF](../results/validation_predictions.csv), [confusion](../results/validation_confusion.svg), [Mock CLI](../results/mock_cli) |
| PENDING OFFICIAL TEST | Dự đoán và Accuracy Test thật | [Lệnh chạy tại chỗ](../QUICK_TEST.md) |
| MANUAL | Trình bày quy trình từng bước tại buổi thi | [Excalidraw](../BT4_Experiments.excalidraw), [báo cáo](../REPORT.md) |
