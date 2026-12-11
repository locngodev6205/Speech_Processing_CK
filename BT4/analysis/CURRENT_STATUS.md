# Trạng thái BT4

<!-- extended-bt4 -->

> Phiên bản bổ sung chọn **S9_G1, tối đa 45 vòng EM**, OOF **867/1.040 (83.37%)**, Mock **86.06%**. CLI mặc định nạp bundle mới. Các nhận xét ghi trước đợt bổ sung ở phần dưới mô tả baseline S7_G2 / 45. [So sánh trước/sau](../experiments/selection/README.md) · [Lưới 24 cấu hình](../experiments/extended_states/README.md) · [Giới hạn EM](../experiments/em_iteration_study/README.md) · [Speaker I](../experiments/speaker_I_analysis/ANALYSIS.md).

<!-- extended-bt4 -->

- Đã kiểm kê Train gồm 20 speaker, 52 lớp và 1.040 WAV.
- Đã chạy 15 tổ hợp với năm fold độc lập người nói. Chốt 7 state × 2 Gaussian/state, MFCC 39 chiều.
- OOF 864/1040 (83.08%). Đã refit 52 mô hình trên toàn Train.
- Đã diễn tập CLI trên fold 1, 175/208 (84.13%). Test chính thức chờ dữ liệu.
- [Kết quả](EXPERIMENT_RESULTS.md) · [Sản phẩm](ARTIFACT_INDEX.md) · [Chạy tại buổi thi](../QUICK_TEST.md)
