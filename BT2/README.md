# BT2 · Nhận dạng nguyên âm bằng MFCC

Từ thư mục gốc của repo, cài thư viện bằng `python -m pip install -r requirements.txt`. Lệnh dưới đây chạy bản cơ bản với năm mẫu huấn luyện và thử nhận dạng một WAV.

```cmd
python -B -m BT2.baseline --data "..\Dataset_vowels" --output "..\KiemTraMFCC" --wav "..\Dataset_vowels\NguyenAmHuanLuyen-16k\04MHB\i.wav"
```

Mỗi WAV cho 13 hệ số MFCC mỗi khung trong ⅓ giữa vùng nguyên âm. Chương trình lấy trung bình theo khung để có một vector cho mỗi người nói, rồi lấy trung bình các vector người nói để có một mẫu cho mỗi nguyên âm. Khi nhận dạng, chương trình tính năm khoảng cách Euclidean và chọn nhãn gần nhất theo thứ tự `a/e/i/o/u`.

`templates_mfcc.npz` lưu ma trận `(5, 13)` kèm thứ tự nhãn. `templates_mfcc.png` vẽ năm vector đó trên cùng đồ thị. Xem [cấu hình và chuỗi MFCC](../speech_processing/MFCC.md) để hiểu ý nghĩa của các hệ số.
