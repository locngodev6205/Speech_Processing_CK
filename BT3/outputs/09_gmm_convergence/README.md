# Gaussian của từng state qua EM

Chạy lại riêng năm HMM đã khóa của D trên đúng 140 WAV Train, 13 MFCC, 4 trạng thái, 1 Gaussian, diagonal covariance và seed gốc. [Cấu hình](protocol.json) · [Script chung](../../scripts/lecturer_visuals.py). Chạy từ BT3 bằng `python scripts/lecturer_visuals.py --data /đường/dẫn/Dataset_vowels`.

Lớp quan sát gọi nguyên hàm khởi tạo và cập nhật của thư viện, sau đó sao chép tham số. Mốc 0 là khởi tạo. Mốc j là tham số sau j M-step. Log-likelihood do monitor gắn vào tham số trước M-step cùng vòng; điểm cuối được tính riêng bằng Forward sau lần cập nhật cuối. [Lịch sử đầy đủ](em_history.json)

Cả năm mô hình tái lập đúng tham số cuối và lịch sử monitor đã lưu, sai khác tuyệt đối lớn nhất bằng **0**. Tất cả variance hữu hạn và dương, mọi mixture weight bằng 1. [Đối chiếu](replay_verification.json)

- [/a/](01_em_snapshots_a.png), [/i/](01_em_snapshots_i.png), [/u/](01_em_snapshots_u.png) dùng cùng khung quan sát trong từng hình, tâm từng state và ellipse có bán trục 2σ của hai chiều MFCC.
- [Quỹ đạo mean](02_mean_trajectories.png) và [thay đổi tham số](04_parameter_changes.png) đọc từ các snapshot thực. Độ đổi là RMS = căn trung bình bình phương hiệu từng phần tử giữa hai mốc liên tiếp, tính riêng theo nhóm tham số. Các nhóm có đơn vị riêng. [CSV](parameter_changes.csv)
- [Log-likelihood và ổn định](03_log_likelihood_and_stability.png) cho thấy /i/ giảm **−1,3508×10⁻⁵** và /u/ giảm **−0,00209534** ở bước cuối mà monitor ghi nhận. Cả hai được đánh dấu decrease vì mức giảm vượt ngưỡng 10⁻⁵ của mã BT3. Điều kiện dừng dùng cải thiện nhỏ hơn tolerance 0,05 và có thể dừng khi điểm giảm. Vì có regularization và không đo riêng mục tiêu có prior, các con số này chỉ xác nhận log-likelihood thô giảm nhẹ. Chưa xác định nguyên nhân riêng của mỗi mức giảm.

Với 13 chiều, một Gaussian có 13 mean và 13 variance khi dùng diagonal, tổng 26 tham số. Full covariance có 13×14/2 = 91 phần tử độc lập và 13 mean, tổng 104. Với 5 lớp × 4 trạng thái, diagonal cần 520 tham số Gaussian so với 2.080 cho full, giảm 75%. D có thêm 15 tham số chuyển trạng thái tự do theo topology, tổng 535.
