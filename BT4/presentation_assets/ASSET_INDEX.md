# Minh chứng kỹ thuật BT4

Mỗi hình mới có SVG và PNG cùng tên. Dùng [kịch bản tạo hình](scripts/build.py) từ BT4 với đối số thư mục Dataset_BT4. Kịch bản đọc WAV và bundle khóa, đối chiếu dự đoán đã lưu, không fit lại. [Diễn giải kỹ thuật](TECHNICAL_EXPLANATION.md)

| Hạng mục | Hình đã có | Hình bổ sung | Dữ liệu / split |
|---|---|---|---|
| Dataset và CV | Bảng speaker, manifest | [Mapping](01_dataset/mapping.svg), [năm fold](01_dataset/folds.svg) | A07, TextLabels, dự đoán OOF S9_G1 |
| Preprocessing | [Spectrogram O37](../outputs/01_preprocessing/example_1.svg), [538/74/23/16](../outputs/01_preprocessing/edge_margin_audit.svg) | [Flow](02_preprocessing/flow.svg), [biên và RMS](02_preprocessing/edges.svg), [tiêu chí cờ](02_preprocessing/audit.svg) | O37 Train |
| MFCC | [Pipeline tổng quan](../outputs/02_mfcc/pipeline.svg) | [Framing](03_mfcc/framing.svg), [power](03_mfcc/power.svg), [Mel](03_mfcc/mel.svg), [DCT](03_mfcc/dct.svg), [Delta](03_mfcc/delta.svg), [Delta-Delta](03_mfcc/delta_delta.svg), [tĩnh](03_mfcc/static.svg), [Delta heatmap](03_mfcc/dynamic.svg), [Delta-Delta heatmap](03_mfcc/acceleration.svg), [39 chiều](03_mfcc/combined.svg) | A07 Train, [CSV](data/mfcc_A07.csv), [giá trị frame](data/mfcc_frame.json) |
| Khởi tạo | Snapshot đã lưu | [Chia pha](04_initialization/phase_split.svg), [pool](04_initialization/pools.svg), [Gaussian](04_initialization/gaussians.svg) | 20 WAV VC007, [thống kê](data/initialization.json) |
| Topology | Ma trận trong bundle | [9 state](05_hmm_topology/topology.svg), [transition](05_hmm_topology/transition.svg) | Snapshot và bundle VC007 refit |
| EM | [52 HMM](../experiments/selection/current/outputs/04_em/em.svg) | [Loop](06_em_training/loop.svg), [posterior](06_em_training/posterior.svg), [snapshot](07_convergence/snapshots.svg), [tham số](07_convergence/parameter_tracks.svg), [likelihood](07_convergence/likelihood.svg) | VC007 refit, posterior trên A07 |
| Forward và Viterbi | Điểm đã lưu | [Flow](08_forward/flow.svg), [trellis đúng](08_forward/trellis_E01.svg), [trellis sai](08_forward/trellis_J02.svg), [52 score đúng](08_forward/scores_E01.svg), [52 score sai](08_forward/scores_J02.svg), [Viterbi E01](09_viterbi/E01.svg), [Viterbi J02](09_viterbi/J02.svg) | Mock fold 1, E01 và J02, mô hình không fit người nói đó |
| Phân bố lớp | Các ô nhầm OOF | [Nhóm nhầm](10_feature_distribution/confused.svg), [nhóm đúng](10_feature_distribution/correct.svg) | Frame Train, ellipse toàn Train, lựa chọn lớp từ OOF |
| Chọn mô hình | [Tái sử dụng](11_model_selection/README.md) | — | OOF 5 fold, EM toàn Train |
| Đánh giá | [Tái sử dụng](12_evaluation/README.md) | — | S9_G1, 1.040 WAV OOF |
| Speaker I | [Variance](../experiments/speaker_I_analysis/figures/overpredicted_parameters.svg), [block sensitivity](../experiments/speaker_I_analysis/figures/block_sensitivity.svg) | [Accuracy S9_G1](13_speaker_I/accuracy.svg), [centroid](13_speaker_I/spectral_centroid_hz.svg), [RMS](13_speaker_I/region_to_edge_rms_db.svg), [Top-K](13_speaker_I/top_k.svg), [đích lỗi](13_speaker_I/prediction_targets.svg) | Âm học từ Train, Top-K/variance/block dùng baseline S7_G2 fold 2 |
| Test | [Hướng dẫn CLI](../QUICK_TEST.md) | [Luồng báo cáo](14_official_test/report.svg) | Test chính thức chờ dữ liệu |
