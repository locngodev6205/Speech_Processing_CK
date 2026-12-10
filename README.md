# BÀI TẬP CUỐI KỲ – PHÂN TÍCH PHỔ VÀ NHẬN DẠNG TIẾNG NÓI

- **Tên học phần:** Phân tích phổ và nhận dạng tiếng nói (Xử lý tiếng nói)
- **Lớp học phần:** `1021693.2610.23.14` (K23KTMT)
- **Giảng viên hướng dẫn:** Ninh Khánh Duy
- **Tên đề tài (bài báo):** *Nhận dạng nguyên âm không phụ thuộc người nói bằng FFT, MFCC và GMM–HMM* *(sẽ cập nhật bổ sung nhận dạng từ rời rạc sau khi tích hợp BT4)*
- **Nhóm thực hiện:** Nhóm 6 (3 thành viên)

| STT | Họ và tên | MSSV | GitHub ID | Phân công |
|---:|---|---|---|---|
| 1 | Hà Minh Khoa | `[Cần bổ sung]` | [Hakhoa1705](https://github.com/Hakhoa1705) | BT1 (FFT) và BT2 (MFCC & K-means) |
| 2 | Nguyễn Hiếu | `102230185` | [nguyenhieu126](https://github.com/nguyenhieu126) | BT3 (MFCC + $\Delta$ và GMM–HMM) |
| 3 | Ngô Văn Lộc | `[Cần bổ sung]` | [locngodev6205](https://github.com/locngodev6205) | BT4 (Nhận dạng từ rời rạc – đang thực hiện) |

---

## 1. Giới thiệu dự án

Kho lưu trữ này tổng hợp mã nguồn, dữ liệu, kết quả thực nghiệm và tài liệu cho đồ án cuối kỳ môn **Phân tích phổ và nhận dạng tiếng nói**. Trên nhánh `main`, nhóm đã tích hợp đầy đủ **BT1, BT2 và BT3** từ các nhánh phát triển chính thức của từng thành viên (`HaKhoa` cho BT1 & BT2, `NguyenHieu` cho BT3) bằng chiến lược Git merge bảo toàn toàn bộ lịch sử commit và thông tin tác giả. **BT4** đang được thành viên phụ trách hoàn thiện và đã có vị trí chờ tích hợp tại [`BT4/`](BT4/README.md).

## 2. Mục tiêu bài tập cuối kỳ

- Xây dựng và đánh giá các hệ thống **nhận dạng năm nguyên âm tiếng Việt không phụ thuộc người nói** (`/a/`, `/e/`, `/i/`, `/o/`, `/u/`) từ tệp âm thanh WAV 16 kHz (mono, PCM 16-bit) theo lộ trình từ đặc trưng phổ tĩnh đến mô hình chuỗi thời gian:
  - **BT1 (20%):** Đặc trưng phổ biên độ FFT ($N_{\text{FFT}} \in \{512, 1024, 2048\}$) và so khớp mẫu bằng khoảng cách Euclidean.
  - **BT2 (20%):** Đặc trưng MFCC 13 chiều ở bản cơ bản (5 mẫu) và bản nâng cao dùng phân cụm K-means ($K \in \{2, 3, 4, 5\}$ tâm/nguyên âm).
  - **BT3 (30%):** Đặc trưng chuỗi MFCC kèm đạo hàm động ($\Delta, \Delta\Delta$) và 5 mô hình Markov ẩn hỗn hợp Gaussian (GMM–HMM), chọn siêu tham số bằng cross-validation theo người nói, huấn luyện bằng Baum–Welch (EM), nhận dạng bằng Forward và minh họa chuỗi trạng thái tối ưu bằng Viterbi.
  - **BT4 (30% – đang thực hiện):** Mở rộng GMM–HMM sang bài toán nhận dạng từ đơn rời rạc với đặc trưng MFCC 39 chiều.

## 3. Tổng quan BT1 – Nhận dạng nguyên âm bằng đặc trưng phổ FFT

- **Nguồn chính thức:** Nhánh `HaKhoa` (commit `956df2b`), thư mục [`BT1/`](BT1/README.md) và module dùng chung [`speech_processing/`](speech_processing/).
- **Quy trình:** Đọc WAV 16 kHz → phân đoạn vùng nguyên âm bằng năng lượng ngắn hạn STE (khung 25 ms / bước trượt 10 ms, ngưỡng $-18\text{ dB}$ so với phân vị 95, nối khe hở $\le 3$ khung, chọn cụm năng lượng lớn nhất) → cắt vùng ổn định $\frac{1}{3}$ giữa → đóng khung Hamming → tính biên độ phổ $|{\text{FFT}}|$ cho $N_{\text{FFT}} \in \{512, 1024, 2048\}$ → trung bình theo khung và theo 28 người nói huấn luyện thành 5 vector mẫu `(5, N_FFT)` → dự đoán nhãn bằng khoảng cách Euclidean nhỏ nhất.
- **Thử nghiệm mở rộng:** Chuẩn hóa RMS vùng $\frac{1}{3}$ giữa về `0.05` (chọn bằng 4-fold CV tách người nói) giúp giảm mạnh lỗi nhầm `/u/ → /i/`.
- **Chi tiết & hướng dẫn:** Xem [`BT1/README.md`](BT1/README.md) và [`results/experiments_bt12/BT1_CHO_HIEU.md`](results/experiments_bt12/BT1_CHO_HIEU.md).

## 4. Tổng quan BT2 – Nhận dạng nguyên âm bằng MFCC và K-means

- **Nguồn chính thức:** Nhánh `HaKhoa` (commit `956df2b`), thư mục [`BT2/`](BT2/README.md) và [`speech_processing/mfcc.py`](speech_processing/mfcc.py).
- **Quy trình:** Trên cùng vùng $\frac{1}{3}$ giữa và khung Hamming như BT1, tính phổ công suất một phía ($N_{\text{FFT}} = 512$), lọc qua 40 bộ lọc Mel, lấy log năng lượng và biến đổi DCT-II trực chuẩn để giữ 13 hệ số $c_0 \dots c_{12}$.
  - **Bản cơ bản (`BT2/baseline.py`):** Trung bình theo khung và theo người nói tạo 5 mẫu `(5, 13)`, so khớp bằng khoảng cách Euclidean.
  - **Bản nâng cao (`BT2/kmeans.py`):** Gom toàn bộ vector MFCC cấp khung thuộc $\frac{1}{3}$ giữa cho từng nguyên âm và học riêng $K \in \{2, 3, 4, 5\}$ tâm bằng `KMeans` (`k-means++`, `n_init=10`, `max_iter=300`, `random_state=42`, Lloyd) tạo $5K$ tâm `(5, K, 13)`. Khi kiểm thử, biểu diễn WAV bằng 1 vector trung bình 13 chiều và gán nhãn theo tâm gần nhất trong $5K$ tâm.
- **Thử nghiệm mở rộng:** Chuẩn hóa Z-score theo từng hệ số (fit trên tập huấn luyện) khắc phục sự áp đảo của hệ số năng lượng $c_0$.
- **Chi tiết & hướng dẫn:** Xem [`BT2/README.md`](BT2/README.md), [`speech_processing/MFCC.md`](speech_processing/MFCC.md) và [`results/experiments_bt12/BT2_CHO_HIEU.md`](results/experiments_bt12/BT2_CHO_HIEU.md).

## 5. Tổng quan BT3 – Nhận dạng nguyên âm bằng MFCC + $\Delta$ và GMM–HMM

- **Nguồn chính thức:** Nhánh `NguyenHieu` (commit `8f367a2`, kế thừa dữ liệu và kết quả từ `299f83f`), notebook chính [`BT3/BT3.ipynb`](BT3/BT3.ipynb).
- **Quy trình:**
  - Quét lưới 27 cấu hình $\{N_{\text{MFCC}} \in \{13, 26, 39\},\; S \in \{3, 4, 5\},\; M \in \{1, 2, 3\}\}$ bằng 5-fold cross-validation tách người nói trên 140 WAV huấn luyện. Cấu hình thắng lưới Baseline là **`26–3–1`** (MFCC + $\Delta$, 3 trạng thái trái-sang-phải, 1 Gaussian hiệp phương sai đường chéo mỗi trạng thái).
  - Đối chiếu 4 phương án trên cùng 5 fold validation: phương án **PA2** giữ **toàn vùng tiếng nói sau STE** (thay vì cắt $\frac{1}{3}$ giữa như Baseline) đạt kết quả cao nhất và được chọn trước khi huấn luyện lại trên toàn bộ 140 WAV huấn luyện.
  - Huấn luyện 5 mô hình GMM–HMM bằng thuật toán **Baum–Welch (EM)** (dừng theo dung sai $\le 0.01$ nat/khung, có kiểm tra đơn điệu & rollback), nhận dạng bằng **Forward** ($\arg\max_v \log P(O \mid \lambda_v)$) và minh họa chuỗi trạng thái tối ưu bằng **Viterbi** trên 5 WAV kiểm thử ngẫu nhiên (seed 42).
- **Chi tiết & tài liệu:** Xem [`BT3/README.md`](BT3/README.md), [`BT3/LyThuyet.md`](BT3/LyThuyet.md) và [`BT3/bao_cao/`](BT3/bao_cao/).

## 6. BT4 – Trạng thái đang thực hiện

- **Trạng thái:** Chưa tích hợp. Thành viên Ngô Văn Lộc ([`@locngodev6205`](https://github.com/locngodev6205)) đang triển khai bài toán nhận dạng từ rời rạc (20 người nói × 52 từ, 39 chiều MFCC + GMM–HMM).
- Xem vị trí chờ và quy ước tích hợp tại [`BT4/README.md`](BT4/README.md).

## 7. Cấu trúc repository

```text
Speech_Processing_CK/
├── README.md                     # Tài liệu tổng quan chính thức của nhóm (nhánh main)
├── .gitignore                    # Quy tắc loại trừ cache, venv, file nhạy cảm
├── requirements.txt              # Thư viện chạy BT1, BT2 và thực nghiệm mở rộng (Python 3.11)
├── Dataset_vowels/               # Bộ dữ liệu nguyên âm 16 kHz (28 người train / 14 người test)
│   ├── NguyenAmHuanLuyen-16k/    # 140 tệp WAV huấn luyện
│   └── NguyenAmKiemThu-16k/      # 70 tệp WAV kiểm thử
├── BT1/                          # Bài 1 – Nhận dạng nguyên âm bằng FFT (từ nhánh HaKhoa)
│   ├── README.md
│   └── fft.py
├── BT2/                          # Bài 2 – Nhận dạng nguyên âm bằng MFCC & K-means (từ nhánh HaKhoa)
│   ├── README.md
│   ├── baseline.py
│   └── kmeans.py
├── speech_processing/            # Module dùng chung cho BT1 & BT2 (STE, MFCC, so khớp, đánh giá)
├── experiments/                  # Kịch bản tái lập validation & cải tiến BT1–BT2
├── results/                      # Kết quả CSV, ma trận nhầm lẫn, đồ thị mẫu BT1–BT2
├── BT3/                          # Bài 3 – Nhận dạng nguyên âm bằng GMM–HMM (từ nhánh NguyenHieu)
│   ├── README.md
│   ├── BT3.ipynb                 # Notebook chính chứa mã nguồn, đối chứng và xuất kết quả
│   ├── LyThuyet.md
│   ├── requirements.txt          # Thư viện đã kiểm tra cho BT3 (Python 3.12)
│   ├── output/                   # Bảng CSV (output/csv/) và hình ảnh (output/picture/)
│   ├── bao_cao/                  # Báo cáo 9 bước và slide BT3
│   └── references/               # Tài liệu tham khảo phần ablation BT3
└── BT4/                          # Vị trí chờ tích hợp Bài 4
    └── README.md
```

## 8. Hướng dẫn cài đặt môi trường

Do BT1–BT2 và BT3 được kiểm thử với hai bộ phiên bản thư viện hơi khác nhau (BT1–BT2 pin `librosa==0.11.0`, `scikit-learn==1.9.1` trên Python 3.11; BT3 pin `numpy==2.5.3`, `scipy==1.18.1`, `pandas==3.0.5` trên Python 3.12), khuyến nghị tạo môi trường ảo tương ứng cho từng nhóm bài:

### Môi trường cho BT1 và BT2 (Python 3.11+)
```bash
python -m venv .venv_bt12
source .venv_bt12/bin/activate      # Windows: .venv_bt12\Scripts\activate
python -m pip install -r requirements.txt
```

### Môi trường cho BT3 (Python 3.12+)
```bash
python -m venv .venv_bt3
source .venv_bt3/bin/activate       # Windows: .venv_bt3\Scripts\activate
python -m pip install -r BT3/requirements.txt
```

## 9. Hướng dẫn chạy từng bài tập

### Chạy BT1 (FFT)
```bash
python -B -m BT1.fft --data Dataset_vowels --output results_check_fft --wav Dataset_vowels/NguyenAmHuanLuyen-16k/04MHB/i.wav
```

### Chạy BT2 (MFCC cơ bản & K-means)
```bash
python -B -m BT2.baseline --data Dataset_vowels --output results_check_mfcc --wav Dataset_vowels/NguyenAmHuanLuyen-16k/04MHB/i.wav
python -B -m BT2.kmeans --data Dataset_vowels --output results_check_mfcc --wav Dataset_vowels/NguyenAmHuanLuyen-16k/04MHB/i.wav
```

### Đánh giá tổng hợp BT1 và BT2 trên tập kiểm thử (70 WAV)
```bash
python -B -m speech_processing.evaluate --data Dataset_vowels --output results
```
*(Tái lập toàn bộ thí nghiệm cải tiến BT1–BT2: `python -B -m experiments.reproduce`.)*

### Chạy BT3 (GMM–HMM)
1. Mở [`BT3/BT3.ipynb`](BT3/BT3.ipynb) bằng VS Code hoặc Jupyter.
2. Chọn kernel của môi trường đã cài `BT3/requirements.txt`.
3. Chọn **Run All**. Notebook tự động đọc `../Dataset_vowels` (hoặc đặt biến môi trường `BT3_DATASET_DIR` nếu lưu dữ liệu ở đường dẫn khác), chạy 5-fold validation trước khi đánh giá tập test và ghi toàn bộ bảng/hình vào [`BT3/output/`](BT3/output/).

## 10. Dataset sử dụng

- Thư mục [`Dataset_vowels/`](Dataset_vowels/) gồm 2 tập tách biệt hoàn toàn theo người nói (16 kHz, mono, PCM 16-bit, mỗi người phát âm đủ 5 nguyên âm `a.wav`, `e.wav`, `i.wav`, `o.wav`, `u.wav`):
  - **Tập huấn luyện (`NguyenAmHuanLuyen-16k`):** 28 người nói × 5 nguyên âm = **140 tệp WAV**.
  - **Tập kiểm thử (`NguyenAmKiemThu-16k`):** 14 người nói × 5 nguyên âm = **70 tệp WAV**.
- *Lưu ý:* Văn bản đề bài gốc ghi 21/21 người nói (105/105 WAV), tuy nhiên bộ dữ liệu thực tế giảng viên cung cấp và đính chính trên Teams gồm 28 người nói huấn luyện (140 WAV) và 14 người nói kiểm thử (70 WAV). Cả ba bài BT1, BT2 và BT3 đều đánh giá trên cùng 70 WAV kiểm thử này.

## 11. Kết quả thực nghiệm

Tất cả số liệu dưới đây được trích trực tiếp từ các tệp CSV đã lưu trong kho lưu trữ ([`results/accuracy.csv`](results/accuracy.csv), [`results/experiments_bt12/final/scores.csv`](results/experiments_bt12/final/scores.csv), [`BT3/output/csv/ablation_summary.csv`](BT3/output/csv/ablation_summary.csv) và [`BT3/output/csv/test_paired_predictions.csv`](BT3/output/csv/test_paired_predictions.csv)):

| Bài tập | Phương pháp / Cấu hình | Validation (140 WAV) | Kiểm thử (70 WAV) | Accuracy test | Minh chứng |
|---|---|---:|---:|---:|---|
| **BT1** | FFT gốc ($N_{\text{FFT}} = 512, 1024, 2048$) | 97/140 (69,29%, 4-fold) | 56/70 | **80,00%** | [`confusion_fft.png`](results/confusion_fft.png), [`templates_512.png`](results/templates_512.png) |
| **BT1** | FFT 512 + chuẩn hóa RMS `0.05` *(mở rộng)* | 121/140 (86,43%, 4-fold) | 62/70 | **88,57%** | [`scores.csv`](results/experiments_bt12/final/scores.csv) |
| **BT2** | MFCC 13 chiều cơ bản (5 mẫu) | 106/140 (75,71%, 4-fold) | 57/70 | **81,43%** | [`templates_mfcc.png`](results/templates_mfcc.png) |
| **BT2** | MFCC + K-means ($K = 2 / 3 / \mathbf{4} / 5$) | 117 / 108 / 116 / 111 | 63 / 60 / **65** / 61 | **92,86%** ($K=4$) | [`confusion_kmeans.png`](results/confusion_kmeans.png) |
| **BT2** | MFCC cơ bản + chuẩn hóa hệ số *(mở rộng)* | 126/140 (90,00%, 4-fold) | 68/70 | **97,14%** | [`scores.csv`](results/experiments_bt12/final/scores.csv) |
| **BT3** | GMM–HMM Baseline `26–3–1` ($\frac{1}{3}$ giữa STE) | 120/140 (85,71%, 5-fold) | 61/70 | **87,14%** | [`grid_accuracy.png`](BT3/output/picture/grid_accuracy.png) |
| **BT3** | GMM–HMM **PA2** `26–3–1` (toàn vùng STE) | **126/140 (90,00%, 5-fold)** | **68/70** | **97,14%** | [`07_em_convergence.png`](BT3/output/picture/07_em_convergence.png), [`test_paired_confusion.png`](BT3/output/picture/test_paired_confusion.png), [`12_viterbi_five_wavs.png`](BT3/output/picture/12_viterbi_five_wavs.png) |
| **BT4** | Nhận dạng từ rời rạc (39 MFCC + GMM–HMM) | *Đang thực hiện* | *Chờ tập test của GV* | *Chưa có* | [`BT4/README.md`](BT4/README.md) |

## 12. Tài liệu tham khảo

1. L. R. Rabiner and R. W. Schafer, *Introduction to Digital Speech Processing*, Foundations and Trends in Signal Processing, Now Publishers, 2008.
2. T. Giannakopoulos, "A method for silence removal and segmentation of speech signals," Tài liệu tham khảo học phần Phân tích phổ và nhận dạng tiếng nói, 2014.
3. Lê Vũ Công Hòa et al., "Xây dựng mô-đun điều khiển bằng giọng nói trong ứng dụng đọc báo điện tử cho người khiếm thị," *Hội nghị Khoa học Công nghệ Thông tin và Ứng dụng (CITA)*, 2017.
4. Ninh Khánh Duy, *Tài liệu giảng dạy học phần Phân tích phổ và nhận dạng tiếng nói (Chương 6: Speech Signal Processing & Mô hình Markov ẩn HMM)*, Trường Đại học Bách khoa – Đại học Đà Nẵng.
