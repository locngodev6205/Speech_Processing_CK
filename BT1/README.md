# BT1 · Nhận dạng nguyên âm bằng FFT

Từ thư mục gốc của repo, cài thư viện bằng `python -m pip install -r requirements.txt`. Lệnh dưới đây học mẫu từ tập huấn luyện và chạy thử với một WAV trên máy. Đổi đường dẫn nếu `Dataset_vowels` nằm ở vị trí khác.

```cmd
python -B -m BT1.fft --data "..\Dataset_vowels" --output "..\KiemTraFFT" --wav "..\Dataset_vowels\NguyenAmHuanLuyen-16k\04MHB\i.wav"
```

Đề yêu cầu ba giá trị `N_FFT` là 512, 1024 và 2048. Chương trình lấy độ lớn `abs(FFT)` của toàn bộ `N_FFT` hệ số trong từng khung ở ⅓ giữa đoạn nguyên âm. Sau đó chương trình lấy trung bình theo khung cho từng WAV, rồi lấy trung bình theo người nói cho từng âm. Khi nhận dạng WAV mới, năm khoảng cách Euclidean được in theo thứ tự `a/e/i/o/u`. Mẫu gần nhất quyết định dự đoán. Nếu bằng nhau, chương trình chọn âm xuất hiện trước theo thứ tự đó.

File `templates.npz` chứa ba ma trận `(5, 512)`, `(5, 1024)` và `(5, 2048)`. Ba hình `templates_512.png`, `templates_1024.png`, `templates_2048.png` vẽ năm mẫu của từng cấu hình. Do độ lớn phổ FFT của tín hiệu thực đối xứng, các hình chỉ hiển thị phần từ 0 tới 8 kHz để dễ đọc. Phép so khớp sử dụng đủ `N_FFT` chiều.

## Đánh giá BT1 và BT2 trên tập test

Chạy từ thư mục gốc của repo:

```cmd
python -B -m speech_processing.evaluate --data "..\Dataset_vowels" --output "..\KetQuaBT1_BT2"
```

- `predictions.csv` ghi từng WAV ở cả tám cấu hình, gồm nhãn thật, nhãn dự đoán và Đúng/Sai. File có lỗi đọc hoặc phân đoạn được ghi lý do và tính sai trong accuracy.
- `accuracy.csv` ghi số đúng, tổng số WAV, accuracy (%) và số lỗi của từng cấu hình.
- `confusion_fft` và `confusion_kmeans` có bản CSV và PNG cho cấu hình tốt nhất của mỗi phương pháp. Hàng là nhãn thật, cột là nhãn dự đoán. Viền xanh đánh dấu âm đúng nhiều nhất, viền cam đánh dấu hàng có nhiều file sai nhất. `best_configurations.csv` ghi các trường hợp đồng hạng và số WAV không có nhãn nếu có lỗi. Khi chọn hình cho một nhóm cấu hình đồng hạng, dùng `N_FFT` hoặc `K` nhỏ nhất.
- `templates_*.png` gồm ba hình FFT và một hình MFCC cơ bản, mỗi hình vẽ năm mẫu học từ train.
