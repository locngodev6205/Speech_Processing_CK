# Đối chiếu yêu cầu giảng viên

> **Phiên bản hiện hành** dùng frame 25 ms (400 mẫu), hop 10 ms (160 mẫu), overlap 60%. Mô hình được chọn trên 7 fold Train là MFCC+Delta 26 chiều, 4 state, 1 Gaussian/state. Kết quả CV 124/140 (88,57%) và Test 58/70 (82,86%). Test đã được sử dụng trước đó. Xem [đối chứng framing](../experiments/framing_comparison/README.md), gồm khóa, mô hình, CSV, đồ thị và cách tái lập baseline. Các số liệu 10 ms / 2,5 ms bên dưới mô tả phiên bản lịch sử.

Đề cuối kỳ lưu tại workspace (tệp Word có tiền tố K23KTMT) là căn cứ xác nhận yêu cầu EM, slide PDF và thời lượng. Thông báo gốc ngày 05/12 chưa có trong các tệp đã kiểm tra. Các mục từ thông báo được đối chiếu theo mô tả nhiệm vụ; mức bắt buộc của từng mục cần xác nhận trên Teams khi nguồn chưa rõ.

| Nội dung | Mức áp dụng | Trạng thái | Bằng chứng và việc còn lại |
|---|---|---|---|
| Quá trình huấn luyện và log-likelihood EM | Bắt buộc theo đề BT3 | PASS | [Lịch sử](../results/final_em.json) và [hình](../outputs/09_gmm_convergence/03_log_likelihood_and_stability.png), có ghi các ca giảm |
| Theo dõi Gaussian qua EM | Bổ sung theo mô tả 05/12 | PASS | [Tham số mỗi bước và hình](../outputs/09_gmm_convergence/README.md) |
| Phân biệt nguyên âm bằng hai chiều gốc | Gợi ý theo mô tả 05/12 | PASS | [c1/c2](../outputs/10_vowel_distributions/01_mfcc_c1_c2.png), [trạng thái của năm lớp](../outputs/10_vowel_distributions/03_all_vowels_same_axes.png) |
| Diagonal covariance | Cấu hình triển khai BT3 | PASS | [Mã HMM](../src/hmm_model.py), [tham số D](../models/D.npz) |
| Số tham số giảm | Nội dung giải thích trong nhiệm vụ | PASS | [So sánh diagonal và full](../outputs/09_gmm_convergence/README.md) |
| Thông tin học phần, lớp, đề tài, giảng viên và thành viên | Yêu cầu README theo mô tả 05/12 | PARTIAL | [README](../README.md) và [khối cho kho nộp](SUBMISSION_README_HEADER.md). Mã lớp, giảng viên và danh sách thành viên chờ xác nhận |
| Slide phù hợp thời lượng | Bắt buộc nộp PDF theo đề, 15 phút nếu làm BT1–3 | PARTIAL | [Canvas BT3](../BT3_Experiments.excalidraw) và hình mới đã có. Chưa có slide PDF BT3 hoàn chỉnh hoặc lượt thuyết trình canh giờ |
| Bản cứng đóng bìa mềm | Theo mô tả 05/12, kiểm tra thủ công | MANUAL | Có mẫu báo cáo của giảng viên và [báo cáo Markdown BT3](../REPORT.md). Cần xác nhận yêu cầu trực tiếp rồi kiểm tra bản in, bìa và nộp |
