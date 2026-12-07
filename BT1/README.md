# BT1 · Nhận dạng nguyên âm bằng FFT

Từ thư mục gốc của repo, cài thư viện bằng `python -m pip install -r requirements.txt`. Lệnh dưới đây học mẫu từ tập huấn luyện và chạy thử với một WAV trên máy. Đổi đường dẫn nếu `Dataset_vowels` nằm ở vị trí khác.

```cmd
python -B -m BT1.fft --data "..\Dataset_vowels" --output "..\KiemTraFFT" --wav "..\Dataset_vowels\NguyenAmHuanLuyen-16k\04MHB\i.wav"
```

Đề yêu cầu ba giá trị `N_FFT` là 512, 1024 và 2048. Chương trình lấy độ lớn `abs(FFT)` của toàn bộ `N_FFT` hệ số trong từng khung ở ⅓ giữa đoạn nguyên âm. Sau đó chương trình lấy trung bình theo khung cho từng WAV, rồi lấy trung bình theo người nói cho từng âm. Khi nhận dạng WAV mới, năm khoảng cách Euclidean được in theo thứ tự `a/e/i/o/u`. Mẫu gần nhất quyết định dự đoán. Nếu bằng nhau, chương trình chọn âm xuất hiện trước theo thứ tự đó.

File `templates.npz` chứa ba ma trận `(5, 512)`, `(5, 1024)` và `(5, 2048)`. Ba hình `templates_512.png`, `templates_1024.png`, `templates_2048.png` vẽ năm mẫu của từng cấu hình. Do độ lớn phổ FFT của tín hiệu thực đối xứng, các hình chỉ hiển thị phần từ 0 tới 8 kHz để dễ đọc. Phép so khớp sử dụng đủ `N_FFT` chiều.
