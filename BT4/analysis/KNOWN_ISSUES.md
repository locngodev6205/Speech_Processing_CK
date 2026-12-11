# Giới hạn

<!-- extended-bt4 -->

> Phiên bản bổ sung chọn **S9_G1, tối đa 45 vòng EM**, OOF **867/1.040 (83.37%)**, Mock **86.06%**. CLI mặc định nạp bundle mới. Các nhận xét ghi trước đợt bổ sung ở phần dưới mô tả baseline S7_G2 / 45. [So sánh trước/sau](../experiments/selection/README.md) · [Lưới 24 cấu hình](../experiments/extended_states/README.md) · [Giới hạn EM](../experiments/em_iteration_study/README.md) · [Speaker I](../experiments/speaker_I_analysis/ANALYSIS.md).

<!-- extended-bt4 -->

- Test chính thức chưa được cấp. Mock fit bỏ toàn bộ người nói fold 1; siêu tham số được chọn qua toàn bộ năm fold nên Mock dùng để diễn tập chương trình.
- Dữ liệu không có căn chỉnh thời điểm bắt đầu/kết thúc âm vị. Biểu đồ, ngưỡng và năng lượng vùng bị cắt hỗ trợ kiểm tra, nhưng không xác nhận mọi âm yếu đều được giữ.
- Nhãn hợp lệ lấy từ mã file theo cấu trúc Train của giảng viên. Nếu Test đổi quy ước hoặc không có nhãn, có thể xuất dự đoán và 52 score ở chế độ `--unlabeled`.
- Ba file PPTX 08/09/10 nêu trong yêu cầu chưa tìm được theo tên trong workspace. Có PDF bài giảng MFCC/HMM và bài báo CITA 2017 để đối chiếu.
