# Bàn giao chuỗi MFCC cho BT3

Chạy từ thư mục gốc của repo với Python 3.11. Trong môi trường Python của nhóm, cài thư viện bằng `python -m pip install -r requirements.txt`. Bộ `Dataset_vowels` có sẵn trong repo. Sửa đường dẫn mẫu bên dưới nếu dùng một bản khác của [Dataset_vowels của thầy](https://drive.google.com/drive/folders/1SusNXGZsUWVgtVE_mUZZauQDS5zrR7bq).

```python
from pathlib import Path

from speech_processing.mfcc import extract_mfcc_sequence

wav = Path("Dataset_vowels/NguyenAmHuanLuyen-16k/04MHB/i.wav")
middle = extract_mfcc_sequence(wav, region="middle")
vowel = extract_mfcc_sequence(wav, region="vowel")
print(middle.shape, vowel.shape)  # (10, 13) (35, 13)
```

Mỗi hàng là một khung theo thứ tự thời gian. Mỗi cột là một trong 13 hệ số `c0…c12`. Đầu vào là đường dẫn WAV mono PCM 16-bit ở 16 kHz.

- `region="middle"` là mặc định, dùng ⅓ giữa vùng nguyên âm cho BT2. BT2 so khớp bằng `middle.mean(axis=0)`. Khi học tâm K-means, lấy các hàng trước khi tính trung bình.
- `region="vowel"` dùng toàn bộ vùng nguyên âm đã phát hiện. Đây là phương án đề xuất để Hiếu và Lộc bắt đầu BT3 với chuỗi dài hơn. Khi nhóm chọn vùng chính thức, dùng cùng lựa chọn cho mọi split.
- Để thử 26 và 39 chiều trong BT3, tính `librosa.feature.delta(vowel, axis=0, order=1, width=9)` và bản `order=2`, rồi ghép theo cột bằng `np.concatenate(..., axis=1)`. Cửa sổ 9 cần ít nhất 9 khung. Với chuỗi từ 3 đến 8 khung, giảm `width` xuống số lẻ lớn nhất vừa chuỗi. Chuỗi dưới 3 khung cần một quy tắc riêng khi đánh giá đặc trưng động. BT3 giữ chuỗi theo từng WAV, gồm ranh giới giữa các WAV khi huấn luyện.

Ở 16 kHz, một khung có 400 mẫu (25 ms), bước trượt 160 mẫu (10 ms) và cửa sổ Hamming. NumPy tính phổ công suất với FFT 512 điểm từ chính các khung đó. `librosa==0.11.0` ánh xạ phổ sang 40 dải Mel kiểu Slaney từ 0 đến 8 kHz, chuyển công suất sang dB với mốc cố định `1.0`, rồi dùng DCT-II chuẩn trực giao để lấy 13 hệ số. Mốc log cố định giúp việc thêm các khung khác vào chuỗi giữ nguyên cách tính của mỗi khung.
