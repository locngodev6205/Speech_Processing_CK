# BT1 · Lý thuyết và kết quả

## 1. Vai trò của từng phương án

| Phương án | Cách tạo đặc trưng | Cách nhận dạng | Vai trò đối chứng |
|---|---|---|---|
| **1A · Bản gốc theo đề** | Lấy phổ biên độ FFT của từng khung trong ⅓ giữa rồi trung bình thành một vector cho mỗi WAV. Giữ mức biên độ gốc. | Tạo một mẫu trung bình cho mỗi nguyên âm. Chọn mẫu có khoảng cách Euclidean nhỏ nhất. | Đo kết quả FFT gốc. Đối chiếu trực tiếp dùng FFT 512. Test chạy thêm FFT 1024 và 2048 theo đề. |
| **1B · Thêm chuẩn hóa L2** | Giữ đúng các khung và phổ trung bình của 1A ở FFT 512, rồi chia vector của từng WAV cho chuẩn L2 của chính vector đó. | Tạo một mẫu mỗi lớp từ các vector đã chuẩn hóa rồi so khoảng cách Euclidean. | Tách tác động của chuẩn hóa khỏi tác động của việc giữ thứ tự. |
| **1D · MFCC** | Tính MFCC c₀–c₁₂ cho từng khung rồi lấy trung bình. | Tạo một mẫu cho mỗi lớp và so khoảng cách Euclidean. | Đối chứng cho nhánh MFCC của 1E. |
| **1E · Kết hợp FFT–L2 với MFCC** | Tạo hai biểu diễn cho cùng WAV. Nhánh thứ nhất dùng vector 1B, nhánh còn lại dùng vector 1D. | Trong mỗi nhánh, chia năm khoảng cách cho tổng của chúng. Trộn điểm với 90% FFT–L2 và 10% MFCC theo tỷ lệ đã chọn trên validation. | Bản nộp, có accuracy cao nhất trong lần chạy. |
| **1F · Giữ thứ tự ba nhóm** | Dùng cùng các khung của 1B. Chia danh sách khung thành ba nhóm liền nhau sớm, giữa, muộn. Tính trung bình phổ từng nhóm và chia cả ba cho chung chuẩn L2 của 1B. | So đúng vị trí với ba mẫu của mỗi lớp. Lấy trung bình đều ba khoảng cách và chọn lớp có điểm thấp nhất. | Đối chứng cho việc giữ thông tin vị trí trong mô hình thuần FFT. |

## 2. Phân đoạn và phổ FFT

WAV được chuyển về biên độ full scale, lấy trung bình kênh nếu có nhiều kênh. Khung có 320 mẫu (20 ms), bước dịch 160 mẫu (10 ms) ở 16 kHz. Năng lượng ngắn hạn của khung là $E_m=\sum_n x_m[n]^2$. Mô hình dùng $10\log_{10}(\max(E_m,10^{-6}))$, ngưỡng Otsu từ histogram 100 bin của phần huấn luyện, và nối các khoảng lặng nội bộ dưới 300 ms. Chọn vùng nguyên âm hợp lệ dài nhất. Với vùng có chiều dài $L$ mẫu, ⅓ giữa là khoảng nửa mở từ $\lfloor L/3\rfloor$ đến $\lfloor 2L/3\rfloor$ tính từ đầu đoạn. Các khung FFT lấy trong vùng này, vùng ngắn hơn một khung dùng toàn bộ mẫu sẵn có.

Nhân khung với cửa sổ Hamming $h[n]$ rồi đệm 0 đến kích thước FFT. Phổ biên độ của khung $m$ là $X_m[k]=|\mathrm{FFT}(x_m h)[k]|$. Phép so khớp 1B và 1F dùng đủ 512 bin. Hình phổ một phía và đồ thị hai bin phục vụ quan sát.

## 3. Công thức tạo đặc trưng và điểm

Với $M$ khung, phổ 1A là $\bar X=M^{-1}\sum_m X_m$. Vector 1B là $\bar X/g$, với $g=\|\bar X\|_2$. Khi $g=0$, giữ vector 0.

Với 1F, ba tập chỉ số $G_j$ chứa các khung liền nhau, cân bằng đến sai khác tối đa một khung. Mỗi khung chỉ thuộc một nhóm. Với $g>0$:

$$
v_j=\frac{1}{g|G_j|}\sum_{m\in G_j}X_m,\qquad
\sum_{j=1}^3\frac{|G_j|}{M}v_j=\frac{\bar X}{g}.
$$

Mẫu $p_{c,j}$ là trung bình đều các vector $v_j$ của người nói train thuộc lớp $c$. Điểm dùng để dự đoán:

$$
s_c=\frac{1}{3}\sum_{j=1}^3\|v_j-p_{c,j}\|_2,\qquad
\hat c=\arg\min_c s_c.
$$

Train dùng lặp vector 1B ở cả ba vị trí nếu WAV có dưới ba khung. Validation và test dùng điểm của 1B trong trường hợp này. Khi hòa điểm, thứ tự ưu tiên là a, e, i, o, u. Ca có lỗi vẫn tính vào mẫu số.

MFCC của 1E dùng phổ công suất FFT 512 và 26 bộ lọc Mel tam giác. Sau khi lấy log năng lượng lọc, dùng DCT-II trực chuẩn, giữ 13 hệ số từ c₀ đến c₁₂ và trung bình theo khung. Với khoảng cách Euclidean đến lớp $c$ của hai nhánh là $d_{B,c}$ và $d_{D,c}$, điểm cuối là

$$
s_c=(1-w)\frac{d_{B,c}}{\sum_j d_{B,j}}+w\frac{d_{D,c}}{\sum_j d_{D,j}}.
$$

Chọn lớp có $s_c$ nhỏ nhất. Nếu tổng khoảng cách của một nhánh bằng 0, nhánh đó đóng góp vector điểm 0. Tỷ lệ MFCC $w$ được thử ở 10%, 25%, 50% và 75%. Chọn tỷ lệ theo số đúng cao nhất của validation, hòa thì lấy tỷ lệ MFCC nhỏ hơn.

## 4. Đánh giá và lý do chọn 1E

Đối chiếu dùng 5 fold tách theo mã người nói. Mỗi fold tính lại ngưỡng STE và mẫu trên phần fit. Sau đó fit toàn bộ 140 WAV train từ 28 người và đánh giá 70 WAV test từ 14 người. Hai tập đều ở 16 kHz. Bộ test đã được dùng trong các lần chạy trước, vì vậy đây là đối chiếu trên dữ liệu cũ. Accuracy tính bằng số WAV đúng chia tổng WAV có nhãn.

**Chọn 1E làm bản nộp** vì đạt accuracy cao nhất ở cả hai tập đối chiếu. Validation chọn 10% MFCC, đạt **129/140 (92,14%)**. Test với trọng số đã chốt đạt **64/70 (91,43%)**. Ca `40MHS/u.wav` minh họa cách điểm MFCC giúp đổi dự đoán từ /i/ ở nhánh FFT–L2 sang /u/ sau khi trộn. Các bảng so sánh và trường hợp 1E vẫn sai nằm trong notebook. [Bảng đối chứng, ma trận và lý do chốt 1E](BT1.ipynb)

[CSV kết quả 1E](output/csv/accuracy_summary.csv) · [Dự đoán từng WAV](output/csv/predictions.csv) · [Ma trận test 1E](output/picture/confusion_test_1e.png)

## 5. Tài liệu và phần thiết kế của nhóm

- Low (2025), §2.3.1, lấy formant ở 15 mốc từ 15% tới 85% thời lượng để mô tả biến thiên phổ nguyên âm tiếng Anh Singapore. [PDF Low](references/Low_2025_Vowel_Spectral_Change.pdf)
- Hillenbrand & Nearey (1999), mục I.B–C và Hình 2, trang in 3511, mô tả đo formant và tái tổng hợp giữ đường formant gốc hoặc làm phẳng để nghiên cứu nhận dạng của người nghe. [PDF Hillenbrand & Nearey](references/Hillenbrand_Nearey_1999_Formant_Contour.pdf)

Hai công trình cung cấp động cơ cho đối chứng 1F về thứ tự thời gian. Trong 1E, việc trộn khoảng cách của FFT–L2 và MFCC, cùng dải tỷ lệ thử trên validation, là lựa chọn thiết kế của nhóm.
