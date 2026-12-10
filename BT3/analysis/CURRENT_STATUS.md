# Trạng thái ngày 10/12/2026

> **Phiên bản hiện hành** dùng frame 25 ms (400 mẫu), hop 10 ms (160 mẫu), overlap 60%. Mô hình được chọn trên 7 fold Train là MFCC+Delta 26 chiều, 4 state, 1 Gaussian/state. Kết quả CV 124/140 (88,57%) và Test 58/70 (82,86%). Test đã được sử dụng trước đó. Xem [đối chứng framing](../experiments/framing_comparison/README.md), gồm khóa, mô hình, CSV, đồ thị và cách tái lập baseline. Các số liệu 10 ms / 2,5 ms bên dưới mô tả phiên bản lịch sử.

Đã hoàn tất baseline FFT, đối chứng MFCC/Mean, GMM-HMM, đặc trưng động, lưới 27 cấu hình, đánh giá lại Test và các nghiên cứu Magnitude/Power và DCT. Cấu hình BT3 khóa trên Train là 13 MFCC, 4 trạng thái, 1 Gaussian, CV 89,29%, Test 63/70 (90,00%). C1 cố định 3 trạng thái đạt 65/70 trên Test đã sử dụng. [Tệp khóa](../results/locked.json) · [So sánh](../results/summary.csv)

DCT Study ghi nhận Log-Mel 26 đạt 129/140 CV, nhưng chưa đánh giá nhánh đó trên một tập Test độc lập. Chưa hoàn thành đối chứng K-means và chưa xác nhận khả năng tổng quát trên corpus khác. [Hạn chế](KNOWN_ISSUES.md)

Snapshot lấy từ workspace BT3 cạnh BT1 tại HEAD nguồn 8e1846b, gồm các tệp BT3 chưa commit ở repo nguồn.

## Trực quan hóa bổ sung

Đã hoàn thành hình Gaussian qua EM và hình c1/c2 theo frame. Tái lập D khớp chính xác tham số và log-likelihood đã lưu. [Checklist](LECTURER_REQUIREMENTS_CHECKLIST.md)

## Bộ slide bảo vệ BT3

Đã dựng 8 slide chính và 2 phụ lục, dự kiến 5 phút 03 giây cho BT3. Đã kiểm tra 10 ảnh render và đối chiếu tiêu đề, liên kết với hướng dẫn. Bản dùng để duyệt nội dung trong kho trung gian. [Bộ trình chiếu và hướng dẫn](../presentation/README.md)
