# Khảo sát ba tham số tiền xử lý BT1

Chạy `MPLBACKEND=Agg python preprocessing_study.py` từ thư mục BT1. Script chỉ mở 140 WAV Train của 28 mã người nói. Mỗi fold giữ trọn 5 WAV của một người, học centroid bằng 27 người còn lại và dự đoán 5 WAV giữ lại. Giai đoạn A có 23 cấu hình duy nhất, ba lát cắt dùng chung một baseline. Giai đoạn B chạy đủ 513 tổ hợp có hop ≤ độ dài frame. Mọi kết quả dùng NFFT 1024, lưới 15,625 Hz, DC Removal, phân đoạn Lab và Hamming đối xứng. Vector baseline được kiểm tra trùng từng phần tử với hàm đặc trưng chính thức.

## Căn cứ trước khi khảo sát

- **Tỷ lệ vùng giữa.** Đề BT1 quy định đúng 1/3. Hillenbrand và cộng sự nghiên cứu biến thiên formant của nguyên âm tiếng Anh, gồm nguyên âm đứng riêng và trong ngữ cảnh phụ âm. Hình 12 nối các phép đo ở 20% và 70% thời lượng, cho thấy biến thiên theo thời gian có thể mang thông tin. Các mốc đo của tác giả khác với tỷ lệ giữ vùng trong BT1. Dải 10–100% là miền thực nghiệm do đề xuất trong yêu cầu. [Hillenbrand, Clark & Nearey (2001), mục III, Hình 12](https://personal.utdallas.edu/~assmann/hcs6367/hillenbrand_clark_nearey01.pdf)
- **Độ dài khung.** IIT Guwahati Virtual Lab, tr. 5, trình bày phân tích tiếng nói ngắn hạn và khoảng khung 10–30 ms. Bài thực hành Time-domain, §3 tr. 8–10, gợi ý 20–30 ms. Khoảng 35–50 ms được giữ trong grid để quan sát đánh đổi khi kéo dài khung. Với cùng loại cửa sổ, độ rộng búp chính giảm xấp xỉ theo 1/T, còn khoảng cách giữa các bin FFT vẫn cố định. Khung dài có thể gộp biến thiên theo thời gian. [Harris (1978), tr. 55 Bảng I và tr. 63 Hình 21](https://www.fceia.unr.edu.ar/prodivoz/Harris_1978.pdf)
- **Bước dịch.** Lab gợi ý 5–10 ms. Các mức 2,5 và 12,5–25 ms dùng để so overlap dày hơn hoặc thưa hơn. Bảng I của Harris báo tương quan giữa trọng số cửa sổ khi dịch, cho thấy tỷ lệ trùng mẫu và độ trùng sau khi nhân cửa sổ là hai đại lượng khác nhau. Ở BT1, `ρ = Σw[n]w[n+H] / Σw[n]²` mô tả riêng cặp cửa sổ Hamming của cấu hình. Nó không đo tương quan thực tế giữa hai phổ giọng nói. [Harris, tr. 55, Bảng I](https://www.scp.byu.edu/docs/pdf/Harris1978windows.pdf#page=5)

## Kết quả

| Lát cắt | Mức theo thứ tự khảo sát | Số đúng / 140 theo thứ tự |
|---|---|---|
| Tỷ lệ (%) | 10 · 20 · 25 · 33,33 · 40 · 50 · 60 · 75 · 100 | 123 · 123 · 124 · **125** · 124 · 124 · 123 · 122 · 121 |
| Khung (ms) | 10 · 15 · 20 · 25 · 30 · 35 · 40 · 50 | **126** · 124 · 124 · 125 · 120 · 120 · 120 · 115 |
| Bước dịch (ms) | 2,5 · 5 · 7,5 · 10 · 12,5 · 15 · 20 · 25 | 124 · 124 · 124 · **125** · 124 · 124 · 123 · 123 |

- **Tỷ lệ.** Đầu, giữa và cuối có trung vị biến thiên phổ cục bộ lần lượt 0,01101 / 0,00745 / 0,00975. Giá trị là trung bình bốn khoảng cách 1−cosine giữa năm phổ Hamming 20 ms dịch 2,5 ms quanh mỗi tâm 1/6, 1/2, 5/6. Vùng giữa ít biến thiên hơn cả hai vùng còn lại ở 76/140 WAV. Đây là phép đo trên phổ FFT, chịu ảnh hưởng của họa âm, nhiễu và biên do Lab cắt. Nó không đo trực tiếp formant hoặc ranh giới chuyển tiếp. Khi giữ 10%, trung vị chỉ còn 1 khung, 44 WAV phải đệm. Khi giữ 100%, trung vị lên 26 khung và số đúng giảm xuống 121 nếu giữ khung 25 ms, hop 10 ms. Trộn phần biến thiên đầu/cuối là một giả thuyết, chưa tách riêng được khỏi thay đổi RMS và cách các khung đóng góp.
- **Độ dài.** Với hop 10 ms và 1/3 giữa, 10 ms cho 126 đúng, 25 ms cho 125, 50 ms cho 115. Dài hơn làm phổ của cùng WAV thể hiện cấu trúc tần số chi tiết hơn, nhưng giảm trung vị số khung từ 9 xuống 5 giữa hai đầu quét. Số đúng là kết quả của toàn bộ biểu diễn, không cô lập một cơ chế âm học duy nhất.
- **Bước dịch.** Với khung 25 ms, hop 2,5 / 10 / 25 ms có overlap 90 / 60 / 0%, tổng 3762 / 988 / 443 khung và tương quan trọng số 0,946 / 0,402 / 0. Trung vị độ đổi tương đối của vector khi bỏ một frame là 0,0084 / 0,0371 / 0,1135. Chỉ số này giảm khi có nhiều khung để lấy trung bình, kể cả khung trùng lặp. Nó không đánh giá độ ổn định qua các lần thu. Thời gian trích đặc trưng cả 140 WAV khoảng 33 / 12 / 8 ms trong lượt đo. Đo trung vị 3 lượt, gồm chia khung, RMS, FFT, trung bình và thống kê từng WAV. Không gồm I/O, phân đoạn và LOSO.
- **Tương tác.** Baseline 1/3, 25 ms, 10 ms đạt **125/140 (89,29%)**. Tốt nhất trong 513 tổ hợp là **100%, 10 ms, 2,5 ms**, đạt **130/140 (92,86%)**. Cùng khung và hop đó, giữ 1/3 đạt **128/140 (91,43%)**, cao nhất trong các cấu hình tuân thủ tỷ lệ của đề. Cấu hình đứng đầu tính 14.788 frame so với 988 của baseline, khoảng 15 lần số frame. Dùng trọn đoạn với 25/10 ms chỉ đạt 121. Xếp hạng và mức tăng mang tính thăm dò vì nhiều cấu hình cùng được so trên một bộ LOSO. Chưa có ước lượng độc lập xác nhận lợi thế.

## Đệm và mẫu dư

Đoạn ngắn hơn khung được chuẩn RMS bằng các mẫu có thật và nối 0 ở cuối để thành một khung. Sau đó, mọi khung tiếp tục được đệm từ độ dài khung đến NFFT 1024. Mẫu dư cuối ở đoạn đủ dài không được dùng. Ví dụ baseline có 0 WAV đệm khung và tổng 11.094 mẫu dư. Từng WAV và từng cấu hình đều có số đếm trong CSV. Hai mốc cắt lấy đối xứng quanh tâm lý tưởng, mỗi biên làm tròn xuống như pipeline hiện hành nên có thể lệch dưới một mẫu.

- [CSV cấu hình và LOSO](configurations.csv)
- [CSV khung, đệm và mẫu dư từng WAV](framing_by_wav.csv)
- [CSV biến thiên phổ tại đầu, giữa và cuối của từng WAV](stability.csv)
