# Phân bố năm nguyên âm trên c1 và c2

Dùng đúng 4.602 frame của 140 WAV, 28 người Train. Số frame /a e i o u/ lần lượt là 944, 947, 920, 950, 841. Một điểm là một frame. Hai trục là c1 và c2 của MFCC gốc, chọn trước theo nhiệm vụ. [Cấu hình](protocol.json) · [CSV frame](train_frames.csv) · [Hình năm lớp](01_mfcc_c1_c2.png)

Các hình [/a/](02_viterbi_states_a.png), [/e/](02_viterbi_states_e.png), [/i/](02_viterbi_states_i.png), [/o/](02_viterbi_states_o.png), [/u/](02_viterbi_states_u.png) và [hình tổng hợp](03_all_vowels_same_axes.png) dùng D đã lưu. Từng WAV được gán state bằng Viterbi dưới HMM của nhãn thật. Phép giải mã dùng cả 13 chiều và thứ tự khung; hình chỉ vẽ hai chiều. Tâm và ellipse 2σ là hình chiếu của Gaussian đường chéo. Các state là pha ẩn do mô hình học được.

Dùng lưới 20×20 trên cùng miền c1/c2 để tóm tắt độ chồng lấn. Sau chuẩn hóa histogram theo từng lớp, tổng khối lượng tối thiểu của hai histogram cao nhất ở /a/–/e/ (0,476), /e/–/o/ (0,376) và /a/–/o/ (0,315). Đây là mô tả phụ thuộc cách chia ô. [CSV chồng lấn](overlap.csv)

Trên Test, D nhầm /e/→/a/ 2 WAV, /e/→/o/ 1 WAV, và nhầm /a/–/o/ ở cả hai chiều. Điều đó phù hợp phần nào với hình chiếu. D cũng nhầm /i/→/u/ 2 WAV dù mức chồng lấn c1/c2 trên Train của cặp này chỉ 0,108. Mô hình chấm cả 13 chiều, đồng thời xét xác suất chuyển state và thứ tự khung. Vì vậy hình 2D giúp xem hình dạng phân bố và phần chồng lấn, nhưng chưa đủ để giải thích từng nhãn dự đoán. [Ma trận chính thức](../../results/confusion.csv) · [PCA hiện có](../01_fft_to_mfcc/11_pca_fft_mfcc.png)

Tái tạo bằng [lecturer_visuals.py](../../scripts/lecturer_visuals.py). Biểu đồ có PNG và SVG cùng tên.
