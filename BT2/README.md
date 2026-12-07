# BT2 · Nhận dạng nguyên âm bằng MFCC

Từ thư mục gốc của repo, cài thư viện bằng `python -m pip install -r requirements.txt`. Lệnh dưới đây chạy bản cơ bản với năm mẫu huấn luyện và thử nhận dạng một WAV.

```cmd
python -B -m BT2.baseline --data "..\Dataset_vowels" --output "..\KiemTraMFCC" --wav "..\Dataset_vowels\NguyenAmHuanLuyen-16k\04MHB\i.wav"
```

Mỗi WAV cho 13 hệ số MFCC mỗi khung trong ⅓ giữa vùng nguyên âm. Chương trình lấy trung bình theo khung để có một vector cho mỗi người nói, rồi lấy trung bình các vector người nói để có một mẫu cho mỗi nguyên âm. Khi nhận dạng, chương trình tính năm khoảng cách Euclidean và chọn nhãn gần nhất theo thứ tự `a/e/i/o/u`.

`templates_mfcc.npz` lưu ma trận `(5, 13)` kèm thứ tự nhãn. `templates_mfcc.png` vẽ năm vector đó trên cùng đồ thị. Xem [cấu hình và chuỗi MFCC](../speech_processing/MFCC.md) để hiểu ý nghĩa của các hệ số.

## Bản nâng cao với K-means

```cmd
python -B -m BT2.kmeans --data "..\Dataset_vowels" --output "..\KiemTraMFCC" --wav "..\Dataset_vowels\NguyenAmHuanLuyen-16k\04MHB\i.wav"
```

Với từng nguyên âm, chương trình gom toàn bộ khung MFCC thuộc ⅓ giữa các WAV train và học riêng `K = 2, 3, 4, 5` tâm bằng scikit-learn. Mình chọn khởi tạo `k-means++`, thử 10 lần khởi tạo cho mỗi mô hình và cố định seed `42` để chạy lại. Khi nhận dạng, chương trình lấy trung bình theo khung thành một vector 13 số, tự tính `5K` khoảng cách Euclidean và chọn nhãn của tâm gần nhất.

`centers_mfcc.npz` lưu ma trận `(5, K, 13)` cho từng `K` cùng thứ tự nhãn và seed. Ví dụ `K=3` in 15 khoảng cách theo thứ tự `a1, a2, a3, e1, …, u3`.

Dùng [lệnh đánh giá BT1 và BT2](../BT1/README.md#đánh-giá-bt1-và-bt2-trên-tập-test) để xuất accuracy của bản cơ bản, accuracy cho cả bốn `K` và ma trận nhầm lẫn trên cùng tập test.
