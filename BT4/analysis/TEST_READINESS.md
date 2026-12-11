# Sẵn sàng tại buổi thi

<!-- extended-bt4 -->

> Phiên bản bổ sung chọn **S9_G1, tối đa 45 vòng EM**, OOF **867/1.040 (83.37%)**, Mock **86.06%**. CLI mặc định nạp bundle mới. Các nhận xét ghi trước đợt bổ sung ở phần dưới mô tả baseline S7_G2 / 45. [So sánh trước/sau](../experiments/selection/README.md) · [Lưới 24 cấu hình](../experiments/extended_states/README.md) · [Giới hạn EM](../experiments/em_iteration_study/README.md) · [Speaker I](../experiments/speaker_I_analysis/ANALYSIS.md). Báo cáo Test ghi riêng số WAV phát hiện, đọc được, chấm được và có nhãn hợp lệ. Cảnh báo hiển thị ở terminal và TEST_REPORT.md.

<!-- extended-bt4 -->

Chạy theo [QUICK_TEST](../QUICK_TEST.md) với bundle `models/final/words.npz` và thư mục Test do giảng viên cung cấp. Khóa mang config trích xuất, phiên bản thư viện, thứ tự 52 từ, seed, checksum Train và checksum pipeline. Phân lớp chỉ nạp mô hình và tính Forward.

Mock là fold Validation số 1, dùng model fit trên 16 speaker ở bốn fold còn lại. Xem [kết quả Mock](../results/mock_cli/test_metrics.json). Kết quả mô phỏng chỉ kiểm tra khâu nhận dữ liệu, dự đoán và xuất báo cáo. Test chính thức đang chờ dữ liệu.
