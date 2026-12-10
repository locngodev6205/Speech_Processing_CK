# BT1 · Nhận dạng nguyên âm bằng phổ FFT

**Kết quả để đưa vào báo cáo.** Trên 70 WAV của 14 người test, cả ba kích thước FFT đều nhận đúng 56 WAV (80,00%) và dự đoán giống nhau từng file. Phép thử chuẩn hóa RMS được chọn bằng validation theo người nói cho FFT 512. Khi học lại với toàn bộ 28 người train, bản này đúng 62/70 (88,57%), sửa được 8 lỗi và phát sinh 2 lỗi mới. [Bảng theo đề](../accuracy.csv) · [So sánh từng WAV](final/paired.csv)

### Dữ liệu và cách nhận dạng

Bản Word ghi 21 người mỗi tập. Thầy đã đính chính trên Teams thành 28 người train và 14 người test. Mỗi người đọc đủ năm âm a, e, i, o, u nên hai tập có 140 và 70 WAV. Tất cả dùng 16 kHz, mono, PCM16. Từ năng lượng từng khung, nhóm tìm cụm tiếng chính, lấy ⅓ giữa rồi chia thành khung 400 mẫu cách nhau 160 mẫu. Mỗi khung nhân một cửa sổ Hamming. [Đề bài](https://docs.google.com/document/d/1_8gTg2odT3VKNFKm1GCjicfSIuFhvuGn/edit) · [Dữ liệu](https://drive.google.com/drive/folders/1SusNXGZsUWVgtVE_mUZZauQDS5zrR7bq) · [Hình phân đoạn](../waveforms_train.png)

Lấy trị tuyệt đối của FFT phức. Mỗi file đóng góp một vector trung bình theo khung. Với mỗi âm, lấy trung bình các vector của 28 người train để tạo một mẫu lớp. Khi nhận WAV mới, tính khoảng cách Euclidean tới năm mẫu rồi chọn nhãn gần nhất. Với FFT 512, chương trình so cả 512 chiều. Hình chỉ cần vẽ 257 bin từ 0 đến 8 kHz vì phổ biên độ tín hiệu thực đối xứng. [Năm mẫu 512](../templates_512.png) · [1024](../templates_1024.png) · [2048](../templates_2048.png)

| Phép đo | Đối chứng | Thay đổi | Quyết định |
|---|---:|---:|---|
| Validation · FFT 512 + RMS | 97/140 | 121/140 | Giữ, tăng trên cả 4 fold |
| Validation · FFT 512 + phổ log | 97/140 | 93/140 | Bỏ, sửa 25 nhưng làm sai thêm 29 |
| Test · FFT 512 + RMS | 56/70 | 62/70 | Tăng 8,57 điểm phần trăm |

Hai kích thước 1024 và 2048 cũng đạt 121/140 với RMS trên validation. Với khung thu cố định 25 ms, tăng số điểm FFT cho thêm vị trí lấy mẫu trên phổ của cùng khung. Kết quả trùng nhãn là quan sát của bộ dữ liệu này. [Bảng so sánh ngoài fold](validation_decisions.csv)

### Một lỗi dẫn tới một giả thuyết

Trong ma trận test gốc, hàng là nhãn thật, cột là dự đoán. Âm /a/ và /i/ cùng đúng 13/14. Âm /u/ sai nhiều nhất, cả 5 ca đều thành /i/. Trên validation train, FFT cũng nhầm 12/28 file /u/ thành /i/. RMS trung vị nhóm nhầm là 0,0352, nhóm đúng là 0,0797. Điều này gợi ý độ lớn tuyệt đối của phổ có thể ảnh hưởng khoảng cách. Nhóm thử đưa RMS của vùng giữa về 0,05 cho cả mẫu học lẫn file cần đoán, giữ nguyên các biên. Số ca /u/→/i/ ngoài fold giảm từ 12 xuống 3. [Ma trận theo đề](../confusion_fft.png) · [Cặp WAV cùng fold, chung thang đo](audit/fft_512.png)

Với test `32MTP/u.wav`, khoảng cách gốc tới /i/ là 10,29 và tới /u/ là 10,39 nên FFT chọn /i/. Sau chuẩn hóa và học lại mẫu, hai khoảng cách là 9,27 và 9,08 nên kết quả đổi sang /u/. Các khoảng cách chỉ so trực tiếp trong cùng cấu hình. [Số đo đầy đủ](final/trace_32MTP_u.json)

**Phạm vi kết luận.** Bốn fold cố định đều giữ toàn bộ WAV của mỗi người ở cùng phía. Mỗi lần học bằng 21 người và chấm 7 người. Kết quả test gốc và một lượt RMS thăm dò đã từng được xem. Điểm test cuối mô tả bộ 14 người này. Để xác nhận khả năng khái quát cần thu thêm người nói độc lập.

**Demo trong 20 giây.** Mở [slide FFT và RMS](demo_fft_rms.pptx) bằng PowerPoint và nhấn F5. Hỏi “Nếu chỉ nhìn 08MLD/u.wav, em sẽ chọn phương pháp nào?” Bấm một lần để hiện điểm trên cả 140 WAV. Chốt bằng số file sửa đúng và số file sai thêm của từng phương pháp. Nếu thầy hỏi về vạch phân đoạn ở đầu bản thu, mở [hình 04MHB/i.wav](audit/04MHB_i.png) và chỉ vào vùng ⅓ giữa.
