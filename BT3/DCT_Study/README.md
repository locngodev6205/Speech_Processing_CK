# DCT trong MFCC của BT3 C1

> Sản phẩm thực nghiệm này sử dụng framing 10 ms / 2,5 ms của BT3.

Thực nghiệm dùng `01MDA/a.wav`, khung **11/21**, từ **515 đến 525 ms** theo thời gian WAV gốc. Vector đầu vào được đối chiếu với nhánh C1-Power đã lưu. Cấu hình gốc dùng FFT 512 một phía, phổ `|rFFT|²/512`, 26 lọc tam giác Slaney, rồi `10 log10(max(y, 10⁻¹⁰))` với ref = 1 và không cắt dải động. DCT-II có `norm="ortho"`, tính dọc theo chỉ số bộ lọc trong từng khung. [Vector 26 giá trị](results/log_mel_vector.csv) · [Cấu hình và khung](results/frame.json)

## Từ 26 giá trị Log-Mel đến 26 hệ số

Đặt $N=26$ và $n,k=0,…,25$. Trọng số cosine thô là $w_{kn}=\cos[\pi k(n+1/2)/N]$. Ma trận trực chuẩn $B$ có phần tử $B_{kn}=\alpha_k w_{kn}$, với $\alpha_0=1/\sqrt{N}$ và $\alpha_k=\sqrt{2/N}$ khi $k>0$. Hệ số $c_k=\sum_{n=0}^{25} B_{kn}x_n$. Hình đánh số dải Mel từ **1 đến 26** để dễ đọc, công thức dùng **0 đến 25**.

- **c0** là mức chung. Cả 26 trọng số thô bằng 1. Với khung này, trung bình Log-Mel là **−28,6541 dB**, tổng là **−745,006** và $c_0=\sqrt{26}\,\bar x \approx -146{,}1076$. Chỉ giữ c0 cho đường ngang ở đúng mức trung bình.
- **c1** biểu diễn độ nghiêng rộng dọc trục Mel. Basis 1 có đầu dương và cuối âm. Dấu của c1 xác định hướng đóng góp.
- **c2** dùng mẫu dương ở hai đầu và âm ở giữa. Hệ số âm lật dấu mẫu đó. **c3, c4** thêm các thay đổi rộng có nhiều thùy hơn.
- **c5 đến c25** tiếp tục mô tả các dao động ngày càng nhanh dọc trục Mel. Vai trò chính xác của từng hệ số thấy trực tiếp trên đồ thị $c_k B_{k,:}$. Chỉ số k mô tả hình dạng biến thiên giữa các dải. Mỗi hệ số dùng toàn bộ 26 dải, và c25 không đại diện riêng vùng tần số âm thanh cao.
- Cả 26 hệ số tính theo công thức khớp với SciPy trong sai số số học. 13 hệ số đầu cũng khớp với đầu ra `librosa` của C1 trên toàn bộ các frame Train.

[26 mẫu cosine và giá trị trọng số](outputs/02_cosine_bases) · [Bốn bước tính c0, c1, c2, c3, c12](outputs/03_coefficients) · [Ma trận và cả 26 hệ số](outputs/04_matrix/01_matrix_times_vector.png) · [CSV hệ số](results/dct_coefficients.csv) · [SciPy DCT-II trực chuẩn](https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.dct.html)

## Tái tạo và ý nghĩa của việc giữ 13 hệ số

Vì $B$ trực chuẩn, $x=B^\mathsf{T}c=\sum_k c_k B_{k,:}$. Mỗi thành phần mang dấu và độ lớn từ hệ số thực tế. Cộng đủ 26 thành phần cho sai lệch cực đại xấp xỉ **1,42 × 10⁻¹⁴ dB** khi kiểm tra bằng IDCT. Với 13 hệ số đầu, RMSE là **1,23 dB**, MAE **1,02 dB**. Tỷ lệ tổng bình phương giữ lại trên chính khung này là **99,85%** khi tính cả c0 và **99,07%** khi bỏ c0 khỏi cả tử lẫn mẫu. C0 một mình đã chiếm **83,47%** tổng bình phương, nhưng chỉ dựng lại đường ngang với RMSE **12,75 dB**.

Tổng bình phương là độ lớn hình học trong không gian Log-Mel, không phải năng lượng vật lý của WAV hay tỷ lệ thông tin nhận dạng. Các con số tái tạo khung này cho thấy 13 hệ số có thể biểu diễn đường bao khá gọn. Chúng không chứng minh 13 là số chiều cho accuracy tốt nhất. Cắt trực tiếp Log-Mel còn 13 chiều bỏ các bộ lọc 14–26. Giữ c0…c12 dùng phép chiếu có đóng góp từ cả 26 dải, sau đó làm trơn khi dựng lại.

[26 thành phần và phép cộng](outputs/05_idct_components) · [Tám mức cùng trục](outputs/06_reconstruction/01_idct_eight_counts.png) · [RMSE, MAE và tỷ lệ tổng bình phương](results/reconstruction_metrics.csv) · [GIF từ 1 đến 26 hệ số](outputs/06_reconstruction/03_reconstruction_animation.gif) · [Cắt dải hay cắt hệ số](outputs/07_cut_vs_dct/01_direct_crop_or_dct.png)

## PCA và DCT trên 4.602 frame Train

Trong đoạn cuối trang in 357 sang đầu trang 358, Davis và Mermelstein dẫn Pols. Trên nguyên âm Hà Lan của ba người nói, sáu eigenvector đầu của covariance từ 17 đầu ra lọc giải thích 91,8% phương sai. Các hướng riêng có hình dạng gần chuỗi cosine và dao động nhanh hơn ở các thành phần sau. Đây là quan sát trên bộ dữ liệu của Pols. [Davis & Mermelstein (1980), DOI 10.1109/TASSP.1980.1163420](https://courses.physics.illinois.edu/ece417/fa2017/davis80.pdf#page=1)

Trên BT3, mỗi frame Train đóng góp một vector Log-Mel. Trừ trung bình từng dải, tính covariance $26\times26$ với mẫu số $n-1$, rồi lấy eigenvector theo thứ tự trị riêng giảm dần. Để so công bằng, phương sai của DCT cũng dùng cùng các frame đã trừ trung bình. Kết quả giữ 13 thành phần cho **97,23% phương sai với PCA** và **96,51% với DCT** theo thứ tự k. Trên ma trận độ tương đồng, PC1 gần nhất với k=0 ($|\cos|=0{,}742$), PC2 gần nhất k=2 (0,710) và PC4 gần nhất k=4 (0,854). Một số PC có hình dạng gần cosine, nhưng các trục và thứ tự không trùng nhau. Dấu vector riêng tùy ý, nên phép đo dùng $(|\cos|)$. PCA khớp với covariance của Train. DCT dùng các trục cố định. [Covariance](results/log_mel_covariance.csv) · [13 PC và các hàng DCT](outputs/08_pca_and_dct) · [Đối chiếu cosine](results/basis_matches.csv) · [Phương sai tích lũy](results/cumulative_variance.csv)

| Biểu diễn của cùng 4.602 frame | Trung bình tuyệt đối Pearson r ngoài đường chéo |
|---|---:|
| Log-Mel 26 | 0,333 |
| DCT 26 | 0,098 |
| MFCC 13 | 0,153 |

So sánh 26 → 26 cho thấy mức tương quan tuyến tính trung bình giảm khoảng **70%** trên bộ dữ liệu này. Mức 0,153 của 13 chiều lấy trên một tập cặp chiều khác. DCT giảm tương quan quan sát được, và một số cặp sau DCT vẫn tương quan. [Ba heatmap cùng thang −1 đến 1](outputs/09_correlation/01_correlation_same_scale.png)

## HMM có cần DCT không?

| Đặc trưng | CV đúng | CV Accuracy | Tham số Gaussian của 5 mô hình | Fit 7 fold (s) | Chấm 140 WAV (ms) |
|---|---:|---:|---:|---:|---:|
| Log-Mel 26 | 129/140 | 92,14% | 780 | 9,47 | 511,83 |
| DCT 26 | 127/140 | 90,71% | 780 | 9,36 | 626,65 |
| MFCC 13 | 124/140 | 88,57% | 390 | 10,87 | 503,54 |

Cả ba nhánh dùng cùng 7 fold theo người nói, 3 trạng thái, 1 Gaussian mỗi trạng thái, covariance đường chéo, cách khởi tạo và seed 20261209. C1 không fit bộ chuẩn hóa đặc trưng. RMS xử lý riêng từng WAV. Mỗi HMM chỉ học từ phần Train của fold. **Thực nghiệm không đọc tập Test.** Nhánh MFCC 13 tái lập toàn bộ nhãn ngoài fold của C1. Mỗi Gaussian có (d) trung bình và (d) phương sai. Hai cấu hình 26 chiều có 790 tham số nếu tính cả chuyển trạng thái tự do, nhánh 13 chiều có 400.

Log-Mel trực tiếp có accuracy cao nhất trong đối chứng này. DCT 26 giữ toàn bộ khả năng dựng lại vector, nhưng đổi hệ tọa độ. Với covariance đường chéo, cùng một họ mô hình trên hai hệ tọa độ có thể biểu diễn các phân bố khác nhau. Cắt xuống 13 chiều làm giảm một nửa số tham số Gaussian và điểm CV giảm thêm 3 WAV trong lượt này. Kết quả áp dụng cho bộ Train, cấu hình HMM và seed đã khảo sát. [Accuracy, tham số, thời gian fit và nhận dạng](results/hmm_comparison.csv) · [Theo fold](results/hmm_folds.csv) · [Dự đoán từng WAV](results/hmm_predictions.csv) · [Confusion Matrix](outputs/10_hmm_control/01_confusion_cv.png) · [Đồ thị chi phí](outputs/10_hmm_control/02_accuracy_parameters_time.png)

Thời gian fit là tổng thời gian của 7 fold, gồm cả 5 HMM mỗi fold. Thời gian nhận dạng là tổng các trung vị từ 7 lượt chấm trên từng fold, tính Forward scoring của 5 HMM sau khi đã trích xuất đặc trưng. Thời gian đo thay đổi theo máy và tải hệ thống.

## Mở và tái lập

[Notebook](DCT_Visualization.ipynb) · [Excalidraw tự chứa hình ảnh](DCT_Study.excalidraw) · [Danh mục hình](results/canvas_manifest.json)

Mở notebook từ thư mục DCT_Study và chạy Run All với môi trường đã cài `BT3/requirements.txt`. Đặt biến môi trường `BT3_DATA` nếu cần chỉ đường dẫn dữ liệu. Ba mô-đun nghiên cứu đọc BT3 và dữ liệu dùng chung, ghi kết quả chỉ vào DCT_Study.
