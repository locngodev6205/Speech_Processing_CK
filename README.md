# Phân tích phổ và nhận dạng tiếng nói

**Học phần** Xử lý tiếng nói  
**Lớp học phần** `1021693.2610.23.14`  
**Giảng viên** Ninh Khánh Duy

| Thành viên | GitHub ID |
|---|---|
| Hà Minh Khoa | [Hakhoa1705](https://github.com/Hakhoa1705) |
| Nguyễn Hiếu | [nguyenhieu126](https://github.com/nguyenhieu126) |
| Ngô Văn Lộc | [locngodev6205](https://github.com/locngodev6205) |

## BT1 và BT2

- [BT1](BT1/README.md) nhận dạng năm nguyên âm bằng FFT.
- [BT2](BT2/README.md) nhận dạng bằng MFCC, gồm bản một mẫu mỗi nguyên âm và bản K-means.
- [Bàn giao chuỗi MFCC cho BT3](speech_processing/MFCC.md) có ví dụ WAV và cách đọc kích thước `(T, 13)`.

## Dữ liệu

[`Dataset_vowels/`](Dataset_vowels/) chứa 140 WAV train của 28 người và 70 WAV test của 14 người. Mỗi người đọc đủ `a/e/i/o/u`, WAV mono PCM 16-bit ở 16 kHz. Bố cục giữ nguyên hai thư mục do thầy chia. Nguồn dữ liệu và yêu cầu bài thi có tại [Drive dataset](https://drive.google.com/drive/folders/1SusNXGZsUWVgtVE_mUZZauQDS5zrR7bq) và [đề chính thức](https://docs.google.com/document/d/1_8gTg2odT3VKNFKm1GCjicfSIuFhvuGn/edit).

## Cài và chạy

Dùng Python 3.11. Từ thư mục gốc repo, với môi trường Python đang dùng cho dự án:

```cmd
python -m pip install -r requirements.txt
python -B -m speech_processing.evaluate --data Dataset_vowels --output results
```

Lệnh đánh giá học mẫu từ `NguyenAmHuanLuyen-16k`, sau đó chấm `NguyenAmKiemThu-16k` ở đủ tám cấu hình. Có thể đổi `--output` sang thư mục khác để đối chiếu một lượt chạy mới với kết quả đã lưu.

| Đầu ra | Nội dung |
|---|---|
| [Kết quả BT1–2](results/README.md) | Tóm tắt, hình và các ca đối chiếu để đưa vào báo cáo và slide |
| [accuracy.csv](results/accuracy.csv) | Số đúng và accuracy của tám cấu hình |
| [predictions.csv](results/predictions.csv) | Nhãn thật, dự đoán và Đúng/Sai của từng WAV |
| [Ma trận BT1](results/confusion_fft.png) và [ma trận BT2](results/confusion_kmeans.png) | Hình 5×5 của các cấu hình có accuracy cao nhất |

Bản kết quả kèm repo được chạy với Python 3.11.9, NumPy 2.4.6, SciPy 1.17.1, librosa 0.11.0, scikit-learn 1.9.1 và Matplotlib 3.11.2.

## Thực nghiệm cải tiến và bàn giao

Hiếu có thể ghép [phần BT1](results/experiments_bt12/BT1_CHO_HIEU.md) và [phần BT2](results/experiments_bt12/BT2_CHO_HIEU.md) vào báo cáo. [Tài liệu vấn đáp cho Khoa](results/experiments_bt12/GIAI_THICH_CHO_KHOA.md) đi từ một WAV qua từng phép thay đổi, chỉ ra các ca tiến bộ, thoái lui và cách đọc mã ở từng commit.

Từ thư mục gốc, chạy lại toàn bộ vào thư mục tạm và đối chiếu với bản lưu bằng lệnh sau.

```cmd
python -B -m experiments.reproduce
```
