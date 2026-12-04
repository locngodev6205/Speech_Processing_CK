# BT1 · Nhận dạng nguyên âm bằng FFT

Mở [BT1_FFT.ipynb](./BT1_FFT.ipynb) rồi chạy **Restart Kernel and Run All Cells**. Notebook có số liệu, các bước xử lý, phân tích lỗi và nguồn hình theo trang. Phần tính toán nằm trong `vowel_fft.py`, đồ thị nằm trong `figures.py`.

Từ thư mục này, dùng Python 3.10 trở lên.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python vowel_fft.py
jupyter lab BT1_FFT.ipynb
```

Đặt bộ WAV do giảng viên cung cấp vào thư mục `Dataset_vowels` bên cạnh `BT1`. Khi chạy từ `BT1`, chương trình đọc `../Dataset_vowels` và tạo `outputs`. Có thể truyền `--data /đường/dẫn/Dataset_vowels --output /đường/dẫn/kết_quả` khi chạy CLI. Bên trong thư mục dữ liệu giữ hai split và cấu trúc `<mã người nói>/<nhãn>.wav`.

Sau khi chạy, các bảng và hình bên dưới có trong thư mục đầu ra.

- [accuracy.csv](./outputs/accuracy.csv), [predictions_512.csv](./outputs/predictions_512.csv), [predictions_1024.csv](./outputs/predictions_1024.csv), [predictions_2048.csv](./outputs/predictions_2048.csv) và [ma trận chính 512](./outputs/confusion_512.csv).
- `dataset.csv` có mốc phân đoạn theo mẫu. `train_loso.csv`, `train_visual_audit.csv` và `train_sensitivity.csv` lưu thí nghiệm trên Train. `centroids.npz` chứa các ma trận đầy đủ kích thước `(5, NFFT)`.
- `outputs/presentation/` có PNG 210 dpi và SVG. Spectrogram trong `03_segmentation_audit.svg` là lớp raster, chữ và trục vẫn là vector.

Dữ liệu giao kèm có 140 WAV Train và 70 WAV Test, trùng 210/210 file của bản ZIP. Đề Word mô tả 105 WAV cho mỗi split. Thực nghiệm này giữ nguyên split theo thư mục. Cả ba NFFT cho 62/70 đúng (88,57%) sau RMS, so với 57/70 (81,43%) với FFT thô cùng ngưỡng.
