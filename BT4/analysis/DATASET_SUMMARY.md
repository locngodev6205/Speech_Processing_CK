# Dataset BT4

Đã kiểm tra đủ **1.040 WAV / 20 speaker A–T / 52 mã VC001–VC052**. Mỗi speaker có đúng một bản ghi cho mỗi mã. Tất cả WAV mono, PCM 16-bit và 16.000 Hz. Không có WAV thiếu, lỗi đọc, trùng PCM hoặc trùng cặp speaker–mã trong tập đã tải. [Kiểm kê gốc](../results/dataset_validation.json)

TextLabels là DOCX có các đoạn mã và từ đan xen, lấy trực tiếp từ XML Unicode trong DOCX. `A01.wav` ánh xạ VC001 → “Chủ”, `A52.wav` ánh xạ VC052 → “Thổ địa”. Giữ nguyên nhãn theo tài liệu nguồn. [Từ vựng](../results/vocabulary.csv)

Vùng dấu mốc giữ lại có median 470 ms, khoảng 290–1.750 ms, tương ứng median 45 frame và khoảng 27–173 frame. Không có WAV cần fallback. Trên 23 WAV, đỉnh STE của các khung nằm hoàn toàn ngoài vùng quan sát còn từ 1% năng lượng đỉnh trở lên. Cao nhất 3,38% ở O37.wav. Đây là cờ để xem lại biên trong đồ thị, không phải một nhãn “phân đoạn sai”. [Thống kê vùng và frame](../results/frame_statistics.csv)

Kiểm tra độ đệm trên Train giữ nguyên ngưỡng và đo số WAV còn cửa sổ ngoài vùng có STE ≥1% đỉnh WAV. Đệm 0 / 50 / 100 / 150 ms lần lượt cho **538 / 74 / 23 / 16 WAV**. Giá trị tỷ số cao nhất bằng 3,38% cho cả 100 và 150 ms. Dùng 100 ms như một lựa chọn bảo thủ với mức giảm cờ lớn so với 50 ms và phần khoảng lặng thêm ít hơn 150 ms. Đây là phép kiểm tra biên, không dùng Accuracy để điều chỉnh padding. [CSV độ đệm](../results/edge_margin_audit.csv) · [Biểu đồ](../outputs/01_preprocessing/edge_margin_audit.svg)
