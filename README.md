# BÀI TẬP CUỐI KỲ – PHÂN TÍCH PHỔ VÀ NHẬN DẠNG TIẾNG NÓI

- **Tên học phần:** Phân tích phổ và nhận dạng tiếng nói (Xử lý tiếng nói)
- **Lớp học phần:** `1021693.2610.23.14` (K23KTMT)
- **Giảng viên hướng dẫn:** Ninh Khánh Duy
- **Tên đề tài (bài báo):** *Nhận dạng nguyên âm không phụ thuộc người nói và nhận dạng từ rời rạc bằng FFT, MFCC, K-means và GMM–HMM*
- **Nhóm thực hiện:** Nhóm 6 (3 thành viên)

| STT | Họ và tên | MSSV | GitHub ID | Phân công |
|---:|---|---|---|---|
| 1 | Hà Minh Khoa | `[Cần bổ sung]` | [Hakhoa1705](https://github.com/Hakhoa1705) | BT1 (FFT) và BT2 (MFCC & K-means) |
| 2 | Nguyễn Hiếu | `102230185` | [nguyenhieu126](https://github.com/nguyenhieu126) | BT3 (MFCC + $\Delta$ và GMM–HMM) |
| 3 | Ngô Văn Lộc | `[Cần bổ sung]` | [locngodev6205](https://github.com/locngodev6205) | BT4 (Nhận dạng 52 từ rời rạc bằng MFCC 39 chiều và GMM–HMM) |

---

## 1. Giới thiệu dự án

Kho lưu trữ này tổng hợp đầy đủ **4 bài tập cuối kỳ** môn **Phân tích phổ và nhận dạng tiếng nói** trên nhánh `main`, tích hợp từ ba nhánh phát triển chính thức của các thành viên (`HaKhoa` cho BT1–BT2, `NguyenHieu` cho BT3, `ngovanloc` cho BT4) bằng chiến lược Git merge bảo toàn toàn bộ lịch sử commit và thông tin tác giả.

Các bài tập được tổ chức theo lộ trình tăng dần về biểu diễn đặc trưng và mô hình hóa tiếng nói không phụ thuộc người nói:
- **BT1 → BT2 (cơ bản → K-means):** Chuyển từ phổ biên độ FFT sang đặc trưng cepstral MFCC 13 chiều và mở rộng từ 1 mẫu trung bình sang nhiều tâm cụm ($5K$ tâm) để xử lý phân tán giọng nói.
- **BT3:** Chuyển từ vector trung bình tĩnh sang chuỗi khung theo thời gian (MFCC + $\Delta$) và mô hình hóa bằng 5 mô hình Markov ẩn hỗn hợp Gaussian (GMM–HMM), đồng thời khảo sát giữ toàn vùng tiếng nói sau STE (PA2) thay vì cắt $\frac{1}{3}$ giữa.
- **BT4:** Mở rộng kiến trúc GMM–HMM sang bài toán **nhận dạng 52 từ rời rạc** với đặc trưng cố định 39 chiều (MFCC + $\Delta$ + $\Delta\Delta$), phân đoạn vùng từ liên tục có đệm biên và lưới tối ưu số trạng thái/Gaussian theo 5-fold cross-validation tách người nói.

## 2. Tóm tắt nội dung và kết quả 4 bài tập

| Bài | Bài toán & phương pháp chính | Nguồn & tài liệu |
|---|---|---|
| **BT1** | Nhận dạng 5 nguyên âm (`/a/, /e/, /i/, /o/, /u/`) bằng phổ biên độ FFT ($N_{\text{FFT}} \in \{512, 1024, 2048\}$) trên $\frac{1}{3}$ giữa vùng STE, so khớp khoảng cách Euclidean; mở rộng chuẩn hóa RMS `0.05`. | Nhánh `HaKhoa` (`956df2b`) · [`BT1/README.md`](BT1/README.md) |
| **BT2** | Nhận dạng 5 nguyên âm bằng 13 hệ số MFCC: bản cơ bản (5 mẫu) và bản K-means ($K \in \{2, 3, 4, 5\}$ tâm/âm, so khớp $5K$ tâm); mở rộng chuẩn hóa Z-score theo từng hệ số. | Nhánh `HaKhoa` (`956df2b`) · [`BT2/README.md`](BT2/README.md) |
| **BT3** | Nhận dạng 5 nguyên âm bằng chuỗi MFCC + $\Delta$ (26 chiều, chuẩn Z) và 5 GMM–HMM trái-sang-phải (`26–3–1`), chọn mô hình trên 5-fold CV (Baseline $\frac{1}{3}$ giữa vs **PA2** toàn vùng STE), nhận dạng bằng Forward và giải mã Viterbi. | Nhánh `NguyenHieu` (`8f367a2`) · [`BT3/BT3.ipynb`](BT3/BT3.ipynb) · [`BT3/README.md`](BT3/README.md) |
| **BT4** | Nhận dạng **52 từ rời rạc** (`VC001`–`VC052`) bằng chuỗi MFCC **39 chiều** (MFCC + $\Delta$ + $\Delta\Delta$), phân đoạn STE vùng từ liên tục có đệm 100 ms + chuẩn hóa RMS, 52 GMM–HMM trái-sang-phải hiệp phương sai đường chéo (`S=7, M=2`), chọn lưới 15 cấu hình bằng 5-fold GroupKFold. | Nhánh `ngovanloc` (`8075c52` / `1108965`) · [`BT4/README.md`](BT4/README.md) · [`BT4/REPORT.md`](BT4/REPORT.md) |

## 3. Tổng quan chi tiết từng bài tập

### 3.1. BT1 – Nhận dạng nguyên âm bằng đặc trưng phổ FFT
- **Mã nguồn:** [`BT1/fft.py`](BT1/fft.py), [`speech_processing/segmentation.py`](speech_processing/segmentation.py), [`speech_processing/templates.py`](speech_processing/templates.py).
- **Quy trình:** Đọc WAV 16 kHz → phân đoạn STE (khung 25 ms / bước trượt 10 ms, ngưỡng $-18\text{ dB}$ so với phân vị 95, nối khe hở $\le 3$ khung, chọn cụm năng lượng lớn nhất) → cắt $\frac{1}{3}$ giữa → cửa sổ Hamming → tính $|{\text{FFT}}|$ trung bình theo khung và theo 28 người nói huấn luyện thành 5 mẫu `(5, N_FFT)` → chọn nhãn theo khoảng cách Euclidean nhỏ nhất.
- **Minh chứng:** [`results/templates_512.png`](results/templates_512.png), [`results/confusion_fft.png`](results/confusion_fft.png), [`results/experiments_bt12/BT1_CHO_HIEU.md`](results/experiments_bt12/BT1_CHO_HIEU.md).

### 3.2. BT2 – Nhận dạng nguyên âm bằng MFCC và K-means
- **Mã nguồn:** [`BT2/baseline.py`](BT2/baseline.py), [`BT2/kmeans.py`](BT2/kmeans.py), [`speech_processing/mfcc.py`](speech_processing/mfcc.py).
- **Quy trình:** Trên cùng vùng $\frac{1}{3}$ giữa và khung Hamming, tính phổ công suất một phía ($N_{\text{FFT}}=512$), 40 bộ lọc Mel, log năng lượng và DCT-II trực chuẩn lấy 13 hệ số $c_0 \dots c_{12}$. Bản cơ bản học 5 mẫu `(5, 13)`; bản K-means gom toàn bộ khung huấn luyện từng nguyên âm học $K \in \{2, 3, 4, 5\}$ tâm (`k-means++`, `n_init=10`, `random_state=42`, Lloyd) và so khớp vector trung bình của WAV test với $5K$ tâm.
- **Minh chứng:** [`results/templates_mfcc.png`](results/templates_mfcc.png), [`results/confusion_kmeans.png`](results/confusion_kmeans.png), [`results/experiments_bt12/BT2_CHO_HIEU.md`](results/experiments_bt12/BT2_CHO_HIEU.md).

### 3.3. BT3 – Nhận dạng nguyên âm bằng MFCC + $\Delta$ và GMM–HMM
- **Mã nguồn & tài liệu:** [`BT3/BT3.ipynb`](BT3/BT3.ipynb), [`BT3/README.md`](BT3/README.md), [`BT3/LyThuyet.md`](BT3/LyThuyet.md), [`BT3/bao_cao/`](BT3/bao_cao/).
- **Quy trình:** Quét lưới 27 cấu hình $\{N_{\text{MFCC}} \in \{13, 26, 39\},\; S \in \{3, 4, 5\},\; M \in \{1, 2, 3\}\}$ bằng 5-fold CV tách người nói → cấu hình thắng lưới Baseline là `26–3–1` (120/140). So sánh 4 phương án ablation trên cùng 5 fold → chọn **PA2** (giữ toàn vùng tiếng nói sau STE, đạt 126/140), huấn luyện lại 5 HMM bằng Baum–Welch (EM) trên toàn bộ 140 WAV train, chấm tập test bằng Forward và giải mã đường trạng thái Viterbi trên 5 WAV test ngẫu nhiên (seed 42).
- **Minh chứng:** [`BT3/output/picture/grid_accuracy.png`](BT3/output/picture/grid_accuracy.png), [`BT3/output/picture/07_em_convergence.png`](BT3/output/picture/07_em_convergence.png), [`BT3/output/picture/test_paired_confusion.png`](BT3/output/picture/test_paired_confusion.png), [`BT3/output/picture/12_viterbi_five_wavs.png`](BT3/output/picture/12_viterbi_five_wavs.png).

### 3.4. BT4 – Nhận dạng 52 từ rời rạc bằng MFCC 39 chiều và GMM–HMM
- **Phụ trách & nguồn:** Ngô Văn Lộc ([`@locngodev6205`](https://github.com/locngodev6205)), nhánh `ngovanloc` (commit triển khai BT4: `8075c52`, merge tip `1108965`).
- **Mã nguồn & tài liệu:** [`BT4/run.py`](BT4/run.py), [`BT4/src/`](BT4/src/), [`BT4/config.json`](BT4/config.json), [`BT4/notebooks/`](BT4/notebooks/) (8 notebook `00`–`07`), [`BT4/REPORT.md`](BT4/REPORT.md), [`BT4/QUICK_TEST.md`](BT4/QUICK_TEST.md).
- **Tiền xử lý & đặc trưng (`BT4/src/preprocessing.py`, `feature_extraction.py`):** Loại DC → STE khung 480 mẫu (30 ms), hop 160 mẫu (10 ms) nhân Hamming → giữ **toàn vùng từ liên tục** giữa hai biên `STE > mean(E)/2` cộng đệm 100 ms (1600 mẫu) mỗi đầu → chuẩn hóa RMS → chia khung 400 mẫu (25 ms), hop 160 mẫu (10 ms), Hamming, `rFFT` 512, 26 băng Mel Slaney, `10 log10` (sàn `1e-10`), DCT-II trực chuẩn lấy 13 hệ số + $\Delta$ ($\pm 2$ khung) + $\Delta\Delta$ → chuỗi $T \times 39$ (không dùng scaler xuyên WAV).
- **Mô hình, huấn luyện & nhận dạng (`BT4/src/hmm_model.py`, `training.py`, `recognition.py`):** 52 mô hình GMM–HMM trái-sang-phải hiệp phương sai đường chéo (`hmmlearn==0.3.3`, `max_iter=45`, `tol=0.05`, `covariance_prior_variance_fraction=0.05`). Chọn siêu tham số bằng **5-fold GroupKFold tách người nói** (`seed=20261209`) trên lưới 15 cấu hình ($S \in \{3,4,5,6,7\} \times M \in \{1,2,3\}$). Cấu hình thắng là **`S=7, M=2`** (57.460 tham số), được huấn luyện lại trên toàn bộ 1.040 WAV train và đóng gói sẵn tại [`BT4/models/final/words.npz`](BT4/models/final/words.npz). Nhận dạng bằng **Forward** và trực quan hóa chuỗi trạng thái bằng **Viterbi**.
- **Minh chứng:** [`BT4/results/cv_grid.csv`](BT4/results/cv_grid.csv), [`BT4/outputs/04_em/em.png`](BT4/outputs/04_em/em.png), [`BT4/outputs/06_grid/grid.png`](BT4/outputs/06_grid/grid.png), [`BT4/outputs/07_validation/confusion.png`](BT4/outputs/07_validation/confusion.png), [`BT4/outputs/05_decoding/viterbi_VC002.png`](BT4/outputs/05_decoding/viterbi_VC002.png).

## 4. Cấu trúc repository

```text
Speech_Processing_CK/
├── README.md                     # Tài liệu tổng quan chính thức của nhóm trên nhánh main
├── .gitignore                    # Loại trừ cache, venv, checkpoint và file nhạy cảm
├── requirements.txt              # Thư viện chạy BT1 & BT2 (Python 3.11)
├── Dataset_vowels/               # Bộ dữ liệu 5 nguyên âm 16 kHz (140 train / 70 test)
├── BT1/                          # Bài 1 – Nhận dạng nguyên âm bằng FFT (HaKhoa)
├── BT2/                          # Bài 2 – Nhận dạng nguyên âm bằng MFCC & K-means (HaKhoa)
├── speech_processing/            # Module dùng chung cho BT1 & BT2 (STE, MFCC, đánh giá)
├── experiments/                  # Kịch bản tái lập validation & cải tiến BT1–BT2
├── results/                      # Bảng CSV, ma trận nhầm lẫn và đồ thị mẫu BT1–BT2
├── BT3/                          # Bài 3 – GMM–HMM nhận dạng nguyên âm (NguyenHieu)
│   ├── BT3.ipynb                 # Notebook chính chứa mã nguồn, đối chứng và xuất kết quả
│   ├── requirements.txt          # Thư viện đã kiểm tra cho BT3 (Python 3.12)
│   ├── output/                   # Bảng CSV (output/csv/) và hình ảnh (output/picture/)
│   └── bao_cao/                  # Báo cáo 9 bước và slide BT3
└── BT4/                          # Bài 4 – GMM–HMM nhận dạng 52 từ rời rạc (ngovanloc)
    ├── README.md                 # Tóm tắt cài đặt và chạy BT4
    ├── QUICK_TEST.md             # Hướng dẫn chạy nhanh với tập Test tại buổi thi
    ├── REPORT.md                 # Tổng mục lục phân tích kỹ thuật BT4
    ├── config.json               # Cấu hình tiền xử lý, MFCC 39 chiều và lưới CV
    ├── requirements.txt          # Thư viện đã kiểm tra cho BT4 (hmmlearn==0.3.3)
    ├── run.py                    # CLI chính (--phase train / predict / test)
    ├── src/                      # Mã nguồn lõi (dataset, preprocessing, feature_extraction, hmm_model, training, recognition, evaluation, visualization)
    ├── models/                   # Mô hình đã huấn luyện sẵn (final/words.npz và mock/words.npz)
    ├── notebooks/                # 8 notebook phân tích từng giai đoạn (00–07)
    ├── results/                  # Bảng CSV/JSON kết quả CV 15 cấu hình và Mock Validation
    ├── outputs/                  # Hình ảnh minh họa PNG/SVG (dataset, STE, MFCC, EM, grid, confusion, Viterbi)
    ├── analysis/                 # Các báo cáo phân tích chuyên sâu & checklist yêu cầu GV
    ├── scripts/                  # Script kiểm tra, chẩn đoán và dựng notebook/Excalidraw
    └── tests/                    # Kiểm thử đơn vị (test_bt4.py)
```

## 5. Dataset sử dụng

| Bộ dữ liệu | Áp dụng | Vị trí / Nguồn | Quy mô thực dùng | Ghi chú |
|---|---|---|---|---|
| **Nguyên âm – Train** | BT1, BT2, BT3 | [`Dataset_vowels/NguyenAmHuanLuyen-16k/`](Dataset_vowels/NguyenAmHuanLuyen-16k/) | **28 người nói × 5 âm = 140 WAV** | 16 kHz, mono, PCM 16-bit (đính chính từ 105 trong đề gốc) |
| **Nguyên âm – Test** | BT1, BT2, BT3 | [`Dataset_vowels/NguyenAmKiemThu-16k/`](Dataset_vowels/NguyenAmKiemThu-16k/) | **14 người nói × 5 âm = 70 WAV** | Độc lập hoàn toàn người nói với tập Train |
| **Từ rời rạc – Train** | BT4 | Tải từ [Google Drive đề BT4](https://drive.google.com/drive/folders/1cI1Osib9oFyVJT878WEDKrw-AWsg-YIc?usp=sharing) *(WAV & `TextLabels.docx` lưu ngoài Git)* | **20 người nói (`A`–`T`) × 52 từ = 1.040 WAV** | 16 kHz, mono, PCM 16-bit, độ dài `0,56–3,14 s` |
| **Từ rời rạc – Test** | BT4 | Giảng viên cung cấp đầu buổi thi | *Chưa có tập Test chính thức* | Đã kiểm chứng sẵn quy trình chạy trên Mock Validation (208 WAV) |

## 6. Hướng dẫn cài đặt môi trường

Mỗi nhóm bài có tập thư viện đã pin độc lập để bảo đảm tái lập chính xác; khuyến nghị tạo môi trường ảo riêng:

- **BT1 & BT2 (Python 3.11+):**
  ```bash
  python -m venv .venv_bt12 && source .venv_bt12/bin/activate
  python -m pip install -r requirements.txt
  ```
- **BT3 (Python 3.12+):**
  ```bash
  python -m venv .venv_bt3 && source .venv_bt3/bin/activate
  python -m pip install -r BT3/requirements.txt
  ```
- **BT4 (Python 3.11 / 3.12):**
  ```bash
  python -m venv .venv_bt4 && source .venv_bt4/bin/activate
  python -m pip install -r BT4/requirements.txt
  ```

## 7. Hướng dẫn chạy từng bài tập

### BT1 và BT2 (chạy từ thư mục gốc repo)
```bash
# Đánh giá tổng hợp cả BT1 và BT2 trên tập kiểm thử (70 WAV)
python -B -m speech_processing.evaluate --data Dataset_vowels --output results

# Chạy thử lẻ từng bài với một WAV
python -B -m BT1.fft --data Dataset_vowels --output results_tmp_fft --wav Dataset_vowels/NguyenAmHuanLuyen-16k/04MHB/i.wav
python -B -m BT2.baseline --data Dataset_vowels --output results_tmp_mfcc --wav Dataset_vowels/NguyenAmHuanLuyen-16k/04MHB/i.wav
python -B -m BT2.kmeans --data Dataset_vowels --output results_tmp_mfcc --wav Dataset_vowels/NguyenAmHuanLuyen-16k/04MHB/i.wav

# Tái lập các thí nghiệm cải tiến BT1–BT2
python -B -m experiments.reproduce
```

### BT3
Mở [`BT3/BT3.ipynb`](BT3/BT3.ipynb) bằng VS Code hoặc Jupyter, chọn kernel `.venv_bt3`, rồi chọn **Run All**. Notebook tự động tìm `../Dataset_vowels` (hoặc dùng biến môi trường `BT3_DATASET_DIR`) và lưu toàn bộ kết quả vào [`BT3/output/`](BT3/output/).

### BT4 (chạy trong thư mục `BT4/`)
```bash
cd BT4

# 1. Nhận dạng một tệp WAV lẻ bằng mô hình đã huấn luyện sẵn (models/final/words.npz)
python run.py --phase predict --wav /duong/dan/den/mot_tu.wav

# 2. Chấm tập kiểm thử chính thức do giảng viên cung cấp tại buổi thi
python run.py --phase test --data /duong/dan/den/thu_muc_Test --out outputs/official_test
# (Nếu thư mục Test kèm TextLabels.docx, thêm: --labels /duong/dan/TextLabels.docx)

# 3. Huấn luyện lại toàn bộ lưới 5-fold CV và mô hình cuối từ tập Train A–T
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py --phase train \
  --data /duong/dan/den/train --labels /duong/dan/den/TextLabels.docx --workers 5
```
Xem thêm hướng dẫn chi tiết buổi thi tại [`BT4/QUICK_TEST.md`](BT4/QUICK_TEST.md).

## 8. Kết quả thực nghiệm

> **Lưu ý phương pháp:** Kết quả được tách riêng theo hai bài toán (**nhận dạng 5 nguyên âm** và **nhận dạng 52 từ rời rạc**); không so sánh trực tiếp độ chính xác giữa hai bài toán khác nhau.

### 8.1. Nhận dạng 5 nguyên âm không phụ thuộc người nói (BT1, BT2, BT3)

Tất cả cấu hình đánh giá trên cùng tập kiểm thử **70 WAV (14 người nói độc lập)**:

| Bài | Phương pháp / Cấu hình | Validation (140 WAV) | Kiểm thử (70 WAV) | Accuracy test | Minh chứng |
|---|---|---:|---:|---:|---|
| **BT1** | FFT gốc ($N_{\text{FFT}} = 512, 1024, 2048$) | 97/140 (69,29%, 4-fold) | 56/70 | **80,00%** | [`confusion_fft.png`](results/confusion_fft.png) |
| **BT1** | FFT 512 + chuẩn hóa RMS `0.05` *(cải tiến)* | 121/140 (86,43%, 4-fold) | 62/70 | **88,57%** | [`scores.csv`](results/experiments_bt12/final/scores.csv) |
| **BT2** | MFCC 13 chiều cơ bản (5 mẫu) | 106/140 (75,71%, 4-fold) | 57/70 | **81,43%** | [`templates_mfcc.png`](results/templates_mfcc.png) |
| **BT2** | MFCC + K-means ($K = 2 / 3 / \mathbf{4} / 5$) | 117 / 108 / 116 / 111 | 63 / 60 / **65** / 61 | **92,86%** ($K=4$) | [`confusion_kmeans.png`](results/confusion_kmeans.png) |
| **BT2** | MFCC cơ bản + chuẩn hóa hệ số *(cải tiến)* | 126/140 (90,00%, 4-fold) | 68/70 | **97,14%** | [`scores.csv`](results/experiments_bt12/final/scores.csv) |
| **BT3** | GMM–HMM Baseline `26–3–1` ($\frac{1}{3}$ giữa STE) | 120/140 (85,71%, 5-fold) | 61/70 | **87,14%** | [`grid_accuracy.png`](BT3/output/picture/grid_accuracy.png) |
| **BT3** | GMM–HMM **PA2** `26–3–1` (toàn vùng STE) | **126/140 (90,00%, 5-fold)** | **68/70** | **97,14%** | [`test_paired_confusion.png`](BT3/output/picture/test_paired_confusion.png) |

### 8.2. Nhận dạng 52 từ rời rạc không phụ thuộc người nói (BT4)

Đánh giá bằng **5-fold GroupKFold tách người nói** trên **1.040 WAV (20 người nói × 52 từ)** với MFCC cố định 39 chiều (nguồn: [`BT4/results/cv_grid.csv`](BT4/results/cv_grid.csv), [`BT4/results/validation_metrics.json`](BT4/results/validation_metrics.json), [`BT4/results/mock/mock_metrics.json`](BT4/results/mock/mock_metrics.json)):

| Giai đoạn / Cấu hình (MFCC 39 chiều) | Số mẫu đánh giá | Số đúng | Độ chính xác | Ghi chú |
|---|---:|---:|---:|---|
| 5-fold CV · `S = 3, M = 1` (mốc cơ sở lưới) | 1.040 WAV (20 người) | 732 | 70,38% | 12.272 tham số, SD fold 10,89% |
| 5-fold CV · `S = 6, M = 2` (xếp hạng 2) | 1.040 WAV (20 người) | 857 | 82,40% | 49.244 tham số, SD fold 9,95% |
| **5-fold CV · `S = 7, M = 2` (cấu hình được chọn)** | **1.040 WAV (20 người)** | **864** | **83,08%** | 57.460 tham số, SD fold 10,12%; đã fit lại toàn bộ 1.040 WAV Train |
| Mock Validation (diễn tập CLI, fold 1) | 208 WAV (4 người) | 175 | 84,13% | Dùng `BT4/models/mock/words.npz` |
| **Tập kiểm thử chính thức (Test)** | *Chờ GV cung cấp* | *Chưa có* | *Chờ buổi thi* | Chạy trực tiếp bằng `BT4/run.py --phase test` với `models/final/words.npz` |

## 9. Tài liệu tham khảo

1. L. R. Rabiner and R. W. Schafer, *Introduction to Digital Speech Processing*, Foundations and Trends in Signal Processing, Now Publishers, 2008.
2. T. Giannakopoulos, "A method for silence removal and segmentation of speech signals," Tài liệu tham khảo học phần Phân tích phổ và nhận dạng tiếng nói, 2014.
3. Lê Vũ Công Hòa et al., "Xây dựng mô-đun điều khiển bằng giọng nói trong ứng dụng đọc báo điện tử cho người khiếm thị," *Hội nghị Khoa học Công nghệ Thông tin và Ứng dụng (CITA)*, 2017.
4. Ninh Khánh Duy, *Tài liệu giảng dạy học phần Phân tích phổ và nhận dạng tiếng nói (Chương 6: Speech Signal Processing & Mô hình Markov ẩn HMM)*, Trường Đại học Bách khoa – Đại học Đà Nẵng.
