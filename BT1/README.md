# BT1 · Hướng dẫn chạy

Bản nộp **1E** nhận dạng năm nguyên âm /a/, /e/, /i/, /o/, /u/ từ WAV bằng cách trộn điểm FFT–L2 và MFCC. Notebook tự chạy từ dữ liệu gốc.

- [BT1.ipynb](BT1.ipynb) chứa mã, công thức, hình minh chứng và bảng đối chứng.
- [LyThuyet.md](LyThuyet.md) giải thích đặc trưng và vai trò của từng phương án.
- `output/csv/` và `output/picture/` chứa bảng, mẫu đặc trưng và PNG của **1E**. Kết quả đối chứng nằm trong notebook.
- `references/` chứa hai PDF về biến thiên phổ theo thời gian.

## Dữ liệu và môi trường

Theo bố cục hiện tại, đặt dữ liệu ở thư mục cùng cấp với `BT1/`:

```text
4. CK/
├── BT1/
│   ├── BT1.ipynb
│   ├── README.md
│   ├── LyThuyet.md
│   ├── output/
│   └── references/
└── Dataset_vowels/
    ├── NguyenAmHuanLuyen-16k/
    │   └── <mã-người-nói>/{a,e,i,o,u}.wav
    └── NguyenAmKiemThu-16k/
        └── <mã-người-nói>/{a,e,i,o,u}.wav
```

Notebook tìm hai thư mục trên trong `../Dataset_vowels/` theo vị trí tập tin. Nếu dữ liệu ở chỗ khác, đặt biến môi trường `BT1_DATASET_DIR` thành đường dẫn tuyệt đối tới thư mục `Dataset_vowels` trước khi khởi động kernel. Dữ liệu dự kiến ở 16 kHz.

## Các bước chạy

Nếu môi trường chưa có thư viện, chạy lệnh sau từ thư mục `BT1/` để cài theo [requirements.txt](requirements.txt).

```bash
../../../.venv/bin/python -m pip install -r requirements.txt
```

1. Mở `BT1.ipynb` trong VS Code với Jupyter.
2. Chọn **Select Kernel** → Python Environments → Python của `.venv` ở thư mục học kỳ. Từ `BT1/`, đường dẫn là `../../../.venv/bin/python`.
3. Bấm **Run All**. Ô cấu hình in đường dẫn interpreter, train và test.
4. Xem bảng validation, test và kết luận ở cuối notebook. Ảnh PNG hiện ngay dưới ô tạo hình. Các tệp 1E được xuất lại vào `output/`.

Lần chạy đóng gói dùng Python 3.12.3 với NumPy, SciPy, pandas, Matplotlib và IPython từ `.venv` hiện có. Lần chạy dùng 140 WAV train và 70 WAV test. Notebook báo lỗi kèm đường dẫn nếu thiếu thư mục WAV.
