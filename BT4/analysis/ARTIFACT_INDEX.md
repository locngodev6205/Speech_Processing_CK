# Danh mục bằng chứng

<!-- extended-bt4 -->

> Phiên bản bổ sung chọn **S9_G1, tối đa 45 vòng EM**, OOF **867/1.040 (83.37%)**, Mock **86.06%**. CLI mặc định nạp bundle mới. Các nhận xét ghi trước đợt bổ sung ở phần dưới mô tả baseline S7_G2 / 45. [So sánh trước/sau](../experiments/selection/README.md) · [Lưới 24 cấu hình](../experiments/extended_states/README.md) · [Giới hạn EM](../experiments/em_iteration_study/README.md) · [Speaker I](../experiments/speaker_I_analysis/ANALYSIS.md).

<!-- extended-bt4 -->

| Hạng mục | Tệp |
|---|---|
| Cấu hình và lệnh | [config.json](../config.json), [run.py](../run.py), [QUICK_TEST](../QUICK_TEST.md) |
| Kiểm kê | [Dataset JSON](../results/dataset_summary.json), [manifest](../results/dataset_manifest.csv), [kiểm tra](../results/dataset_validation.json), [52 từ](../results/vocabulary.csv), [frame](../results/frame_statistics.csv) |
| Speaker CV | [Ánh xạ](../results/speaker_folds.csv), [protocol](../results/protocol.json), [lưới](../results/cv_grid.csv), [từng fold và EM](../results/cv_folds) |
| Validation | [Dự đoán OOF](../results/validation_predictions.csv), [confusion SVG](../results/validation_confusion.svg), [accuracy từng từ](../results/validation_accuracy_by_word.csv), [accuracy từng speaker](../results/validation_accuracy_by_speaker.csv), [lỗi](../results/validation_errors.csv), [cặp nhầm](../results/confusion_pairs.csv) |
| Bundle chính thức | [Khóa](../models/final/locked.json), [52 HMM](../models/final/words.npz), [EM của 52 HMM](../results/final_em.json) |
| Mock | [Model fold 1](../models/mock/words.npz), [thử CLI](../results/mock_cli), [bảng điểm của 52 lớp](../results/mock/mock_scores.csv) |
| Trình bày | [Notebook](../notebooks), [Canvas độc lập](../BT4_Experiments.excalidraw), [hình PNG và SVG](../outputs) |
