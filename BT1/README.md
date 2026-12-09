# BT1 · Nhận dạng nguyên âm bằng phổ FFT

## Cấu hình chính thức

Đọc PCM16 mono 16 kHz, bỏ DC rồi dùng nhánh năng lượng thích nghi của Time-domain Lab. Phân đoạn dùng Hamming **480 mẫu (30 ms)**, dịch **160 mẫu (10 ms)**, lấy ngưỡng **T = mean(E)/2** và dải liên tiếp dài nhất. Từ đoạn nguyên âm giữ đúng **1/3 giữa** theo đề. RMS tính trên các mẫu của toàn đoạn giữa, mỗi mẫu một lần.

Trích phổ với **frame 160 mẫu (10 ms), hop 40 mẫu (2,5 ms), overlap 75%**. Dùng Hamming đối xứng `w[n] = 0,54 − 0,46 cos(2πn/159)` cho `n = 0…159`. Thêm **352 / 864 / 1888** mẫu 0 tương ứng NFFT 512/1024/2048. Giữ độ lớn phổ hai phía, trung bình theo khung để có vector của một WAV, rồi lấy trung bình các WAV theo từng nguyên âm trên Train. Dự đoán bằng centroid có khoảng cách Euclidean nhỏ nhất.

## Chạy lại

Trong thư mục BT1, dùng `python -m pip install -r requirements.txt`, rồi chạy `python vowel_fft.py` hoặc **Run All** ở [notebook](BT1_FFT.ipynb). Dữ liệu mặc định là `../Dataset_vowels`, có 140 WAV Train của 28 mã và 70 WAV Test của 14 mã. Để tái lập truy vết lỗi bằng hai bộ đặc trưng dùng `python framing_error_analysis.py`.

Bản [baseline 1/3 · 25 ms · 10 ms](../BT1-baseline-25ms/README.md) chứa mã, notebook, đầu ra và slide của cấu hình trước. Bản [đối chứng STE −20 dB](../BT1-baseline-ste/README.md) là nghiên cứu cũ hơn.

## Vì sao chọn cấu hình này

- **Vùng ổn định.** Đề Word yêu cầu lấy 1/3 giữa. Hillenbrand, Clark và Nearey đo chuyển động formant theo thời gian ở nguyên âm tiếng Anh, gồm so các mốc 20% và 70% ở Hình 12. Điều này cho thấy vị trí lấy phổ có thể ảnh hưởng kết quả. Các mốc trong bài báo không quy định tỷ lệ 1/3 của BT1. [Đề Word, tr. 2–3](<../K23KTMT_Yêu cầu bài thi CK_Phân tích phổ và nhận dạng tiếng nói.docx>) · [Hillenbrand và cộng sự (2001)](https://personal.utdallas.edu/~assmann/hcs6367/hillenbrand_clark_nearey01.pdf)
- **Khung ngắn và overlap.** Virtual Lab IIIT Hyderabad dùng khoảng 10–30 ms để xét tín hiệu tiếng nói trong thời gian ngắn và lưu ý đánh đổi độ phân giải tần số. Davis và Mermelstein dùng Hamming 25,6 ms và bước 6,4 ms ở một cấu hình nhận dạng từ, tương ứng overlap 75%. Harris phân tích tương quan giữa các cửa sổ Hamming chồng lấn. Các nghiên cứu này cung cấp căn cứ xét cách chia khung. Cặp **10/2,5 ms** của BT1 được chọn bằng thực nghiệm trên bộ WAV hiện có. [Virtual Lab](https://ssp-iiith.vlabs.ac.in/exp/short-time-spectrum-analysis/theory.html) · [Davis & Mermelstein (1980), tr. 359](https://courses.physics.illinois.edu/ece417/fa2017/davis80.pdf#page=3) · [Harris (1978), Bảng I](https://www.scp.byu.edu/docs/pdf/Harris1978windows.pdf#page=5)
- **Quá trình lựa chọn.** Khảo sát độc lập cho thấy đổi sang frame 10 ms ở hop 10 ms đạt 126/140, còn nếu chỉ giảm hop xuống 2,5 ms ở frame 25 ms thì được 124/140, so với 125/140 của baseline. Trên lưới tương tác Train, cặp 10/2,5 ms đạt 128/140 khi giữ 1/3 và 130/140 khi giữ 100%. Ba cấu hình đã chốt được chấm lại trên **cùng Test đã từng sử dụng** và lần lượt đạt 60, 64, 63 trên 70 WAV. Quyết định cuối giữ đúng tỷ lệ đề bài và sử dụng cặp frame/hop mới. Khảo sát đánh giá trên dữ liệu BT1, chưa xác nhận kết quả cho một tập độc lập khác. [Khảo sát từng tham số](outputs/preprocessing_study/04_ofat_frames_timing.png) · [Heatmap](outputs/preprocessing_study/06_interaction.png) · [Ba cấu hình trên Test](outputs/preprocessing_study/test_reevaluation/README.md)

## Ví dụ 01MDA/a.wav

WAV có 17.875 mẫu. 109 khung phân đoạn cho ngưỡng 0,000301138. Vùng tìm được là [6880, 9760) mẫu, tương ứng [430, 610) ms. 1/3 giữa là [7840, 8800), 960 mẫu với RMS 0,120412. Có **21 khung** bắt đầu tại **7840 + 40k, k = 0…20**, từ 490 đến 540 ms, với khung cuối hết tại 550 ms.

Chuỗi kích thước ở NFFT 512 là **960 → 21×160 → 21×512 → vector 512 → 5×512 centroid**. Ở hai NFFT còn lại thay 512 bằng 1024 hoặc 2048. Trong fold giữ riêng 01MDA, năm khoảng cách ở NFFT 512 lần lượt là 69,57 / 114,29 / 180,74 / 111,25 / 184,29 theo thứ tự /a e i o u/. Dự đoán /a/. [Hình framing và FFT](outputs/presentation/04_framing_fft.png) · [Hai cấp trung bình](outputs/presentation/05_feature_averaging.png) · [Ví dụ so khớp](outputs/presentation/research/13_example_trace.png)

## Kết quả chính thức

Cả ba NFFT đều đạt **128/140 LOSO (91,43%)** và **64/70 Test (91,43%)**. Toàn bộ nhãn dự đoán trùng nhau giữa ba NFFT. Ma trận báo cáo chọn 512 theo quy tắc hòa. Tổng số khung Train/Test là 4.602/2.191. [Kết quả CSV](outputs/accuracy.csv) · [Ma trận NFFT 512](outputs/presentation/08_confusion_512.png) · [Báo cáo sáu lỗi và bốn WAV được sửa đúng](outputs/framing_error_analysis/README.md)

[Excalidraw](<../../Excalidraw/BT1 - FFT Vowel Recognition.excalidraw.md>) · [Hình PNG/SVG](outputs/presentation) · [Slide Canva 16:9](outputs/presentation/slides)
