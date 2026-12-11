# Nhận dạng nguyên âm và từ rời rạc

- **Học phần** — Phân tích phổ và nhận dạng tiếng nói (Xử lý tiếng nói)
- **Lớp học phần** — `1021693.2610.23.14` (K23KTMT)
- **Giảng viên** — Ninh Khánh Duy
- **Nhóm thực hiện** — Nhóm 6

| Họ và tên | GitHub ID | Phân công |
|---|---|---|
| Hà Minh Khoa | [Hakhoa1705](https://github.com/Hakhoa1705) | BT1, BT2 |
| Nguyễn Hiếu | [nguyenhieu126](https://github.com/nguyenhieu126) | BT3 |
| Ngô Văn Lộc | [locngodev6205](https://github.com/locngodev6205) | BT4 |

## Giới thiệu

BT1–BT3 nhận dạng năm nguyên âm /a/, /e/, /i/, /o/, /u/. BT4 nhận dạng 52 từ rời rạc. Các bài lần lượt sử dụng phổ FFT, mẫu MFCC và tâm K-means, rồi chuỗi MFCC với mô hình GMM–HMM. Repo có mã chạy, notebook minh chứng, mô hình đã lưu và kết quả theo từng bài.

## Phương pháp và kết quả

| Bài | Phương pháp | Cải tiến hoặc cấu hình chọn |
|---|---|---|
| **BT1** | Phân đoạn theo năng lượng ngắn hạn (STE), lấy ⅓ giữa, tính phổ FFT trung bình và so khớp Euclidean. Khảo sát FFT 512, 1024 và 2048 điểm. | FFT 512 với chuẩn hóa RMS mức 0,05. |
| **BT2** | Rút MFCC 13 chiều, đối sánh với mẫu trung bình hoặc tâm K-means theo nguyên âm. Khảo sát K từ 2 đến 5. | Chuẩn hóa từng hệ số MFCC trong phương án một mẫu mỗi âm. |
| **BT3** | Dùng chuỗi MFCC và đặc trưng động để học năm GMM–HMM bằng Baum–Welch. Forward chọn nhãn, Viterbi minh họa đường trạng thái. | Dò 27 cấu hình trên Baseline, chọn 26 chiều (MFCC + Δ), 3 trạng thái, 1 Gaussian/trạng thái. PA2 giữ toàn vùng sau STE thay cho ⅓ giữa. |
| **BT4** | Dùng MFCC + Δ + ΔΔ (39 chiều). Huấn luyện 52 GMM–HMM trái sang phải với hiệp phương sai chéo bằng EM trong `hmmlearn`. Forward chọn từ, Viterbi minh họa đường trạng thái. | Giữ vùng liên tục sau STE, đệm biên 100 ms theo [kiểm tra biên trên Train](BT4/results/edge_margin_audit.csv) và chuẩn hóa RMS. Chọn 9 trạng thái, 1 Gaussian/trạng thái từ lưới mở rộng 24 cấu hình. |

Ở BT1–BT2, validation dùng 4 fold theo người nói. BT3 dùng 5 fold theo người nói. Ba bài dùng chung tập Test 70 WAV của 14 người nói khác Train.

| Bài | Phương án | Validation | Test |
|---|---|---:|---:|
| BT1 | FFT gốc (cả ba kích thước) | 97/140 | 56/70 (80,00%) |
| BT1 | FFT 512 + RMS | 121/140 | **62/70 (88,57%)** |
| BT2 | MFCC cơ bản | 106/140 | 57/70 (81,43%) |
| BT2 | MFCC + K-means, K = 4 | 116/140 | 65/70 (92,86%) |
| BT2 | MFCC cơ bản + chuẩn hóa hệ số | 126/140 | **68/70 (97,14%)** |
| BT3 | Baseline 26–3–1 | 120/140 (85,71%) | 61/70 (87,14%) |
| BT3 | PA2 26–3–1 | 126/140 (90,00%) | **68/70 (97,14%)** |

K = 4 đạt điểm Test cao nhất trong dải K cơ bản. K = 2 đạt điểm validation cao nhất trong dải đó (117/140) và là mốc của [thí nghiệm K-means + RMS](results/experiments_bt12/final/scores.csv).

| BT4 | Kết quả | Phạm vi |
|---|---:|---|
| Mốc 3 trạng thái, 1 Gaussian | 732/1.040 (70,38%) | 5-fold CV theo người nói |
| S9_G1, 9 trạng thái và 1 Gaussian | **867/1.040 (83,37%)** | Dự đoán ngoài fold trên Train. Mô hình cuối được fit lại trên toàn bộ 1.040 WAV Train. |
| Mock Validation | 179/208 (86,06%) | Diễn tập trên 4 người nói của fold 1 bằng mô hình mock |
| Test chính thức | **196/260 (75,38%)** | 260 WAV từ 5 người nói khác Train. [Kết quả test](BT4/results/test_official/TEST_REPORT.md) |

## Dữ liệu

| Bộ dữ liệu | Tập | Người nói | Lớp | WAV | Vị trí |
|---|---|---:|---:|---:|---|
| Nguyên âm | Train | 28 | 5 | 140 | [NguyenAmHuanLuyen-16k](Dataset_vowels/NguyenAmHuanLuyen-16k/) |
| Nguyên âm | Test | 14 | 5 | 70 | [NguyenAmKiemThu-16k](Dataset_vowels/NguyenAmKiemThu-16k/) |
| Từ rời rạc | Train | 20 | 52 | 1.040 | [Drive của đề BT4](https://drive.google.com/drive/folders/1cI1Osib9oFyVJT878WEDKrw-AWsg-YIc?usp=sharing) · [manifest](BT4/results/dataset_manifest.csv) |
| Từ rời rạc | Test chính thức | 5 | 52 | 260 | Thư mục Test do giảng viên cung cấp |

WAV nguyên âm trong repo là mono PCM 16-bit, 16 kHz. Mỗi thư mục con theo người nói có đủ `a.wav`, `e.wav`, `i.wav`, `o.wav`, `u.wav`. BT4 lưu mô hình và thống kê trong Git. WAV Train A–T và `TextLabels.docx` được tải riêng khi cần huấn luyện lại.

## Cấu trúc repo

```text
├── Dataset_vowels/
├── BT1/fft.py
├── BT2/                       # baseline.py và kmeans.py
├── BT3/                       # BT3.ipynb, output/, bao_cao/
├── BT4/                       # run.py, config.json, src/, notebooks/, models/, results/, outputs/
├── speech_processing/         # Xử lý tín hiệu và đánh giá BT1–BT2
├── experiments/              # Tái lập thí nghiệm BT1–BT2
├── results/                  # Kết quả BT1–BT2
└── requirements.txt
```

## Cài đặt

Chạy từ thư mục gốc. Khuyến nghị Python 3.12 và môi trường riêng cho từng nhóm bài vì phiên bản scikit-learn của BT1–BT2 và BT4 khác nhau. Tệp requirements của BT3 ghi Python 3.12.3.

| Bài | Môi trường mẫu | Thư viện |
|---|---|---|
| BT1–BT2 | `.venv-bt12` | [requirements.txt](requirements.txt) |
| BT3 | `.venv-bt3` | [BT3/requirements.txt](BT3/requirements.txt) |
| BT4 | `.venv-bt4` | [BT4/requirements.txt](BT4/requirements.txt) |

Ví dụ cho BT1–BT2. Với BT3 hoặc BT4, thay cả tên môi trường và đường dẫn requirements theo bảng.

**Ubuntu/Linux**

```bash
python3.12 -m venv .venv-bt12
source .venv-bt12/bin/activate
python -m pip install -r requirements.txt
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv-bt12
.\.venv-bt12\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Chạy chương trình

### BT1 và BT2 · Nhận dạng WAV và đánh giá

Kích hoạt môi trường BT1–BT2. Các lệnh nhận dạng bên dưới học mẫu trên Train rồi in nhãn cho WAV được chỉ định. Thay đường dẫn `--wav` để thử tệp khác.

```bash
python -B -m BT1.fft --data Dataset_vowels --output runs/bt1 --wav Dataset_vowels/NguyenAmKiemThu-16k/42FQT/e.wav
python -B -m BT2.baseline --data Dataset_vowels --output runs/bt2 --wav Dataset_vowels/NguyenAmKiemThu-16k/42FQT/e.wav
python -B -m BT2.kmeans --data Dataset_vowels --output runs/bt2-kmeans --wav Dataset_vowels/NguyenAmKiemThu-16k/42FQT/e.wav

python -B -m speech_processing.evaluate --data Dataset_vowels --output runs/bt12
python -B -m experiments.reproduce --data Dataset_vowels --output runs/bt12-reproduce
```

`evaluate` xuất `accuracy.csv`, dự đoán từng WAV và ma trận nhầm lẫn của các phương pháp cơ bản. `reproduce` tái lập cả thí nghiệm cải tiến và đối chiếu kết quả đã lưu.

### BT3 · Notebook và kết quả từng WAV

Mở [BT3.ipynb](BT3/BT3.ipynb) bằng VS Code hoặc Jupyter, chọn kernel `.venv-bt3` rồi **Run All**. Notebook mặc định dùng `Dataset_vowels/`, chạy validation, fit mô hình đã chọn và chấm Test. Đặt `BT3_DATASET_DIR` nếu WAV nằm ở nơi khác. Đặt `BT3_OUTPUT_DIR` trước khi khởi động kernel nếu cần ghi sang thư mục mới. Notebook mặc định lưu trong [BT3/output](BT3/output/).

Để xem nhận dạng một WAV đã đánh giá, tra tên tệp trong [bảng dự đoán và điểm Forward](BT3/output/csv/test_paired_predictions.csv) hoặc mở [minh họa 42FQT/e.wav](BT3/output/picture/slide_wav_01_42FQT_e.png). Nhận dạng trong repo này đi qua notebook. BT3 chưa có CLI WAV lẻ.

### BT4 · Dùng mô hình đã huấn luyện tại buổi thi

Kích hoạt môi trường BT4 từ gốc, rồi chạy các lệnh sau. Thay các đường dẫn ví dụ bằng đường dẫn thật trên máy.

```bash
cd BT4
python -B run.py --phase predict --wav "/duong/dan/mot-tu.wav"
python -B run.py --phase test --data "/duong/dan/Test" --out outputs/official_test
```

CLI mặc định dùng [models/final/words.npz](BT4/models/final/words.npz). Với tên chuẩn như `X01.wav`, chương trình suy nhãn thật là VC001. Thêm `--labels "/duong/dan/TextLabels.docx"` để kiểm tra từ vựng nếu có tệp nhãn. Nếu tên WAV không chứa nhãn thật, dùng `--unlabeled` để chỉ dự đoán.

Xem `TEST_REPORT.md`, `test_metrics.json`, `test_predictions.csv`, `test_scores.csv` và ma trận `test_confusion.png` trong thư mục đầu ra khi có nhãn. Trước khi báo accuracy, kiểm tra số WAV tìm thấy, số WAV chấm được, số có nhãn và lỗi đọc. Nếu cần huấn luyện lại từ WAV Train và `TextLabels.docx`, xem [README BT4](BT4/README.md). Các [notebook BT4](BT4/notebooks/) dùng để xem lại kết quả từng bước.

## Tra cứu mã và minh chứng

| Bài | Mã / Notebook | Hướng dẫn | Kết quả |
|---|---|---|---|
| BT1 | [FFT](BT1/fft.py) | [BT1](BT1/README.md) | [Accuracy gốc](results/accuracy.csv) · [FFT + RMS](results/experiments_bt12/final/scores.csv) · [Ma trận FFT](results/confusion_fft.png) |
| BT2 | [MFCC](BT2/baseline.py) · [K-means](BT2/kmeans.py) | [BT2](BT2/README.md) | [Accuracy gốc](results/accuracy.csv) · [Chuẩn hóa](results/experiments_bt12/final/scores.csv) · [Ma trận K-means](results/confusion_kmeans.png) |
| BT3 | [Notebook](BT3/BT3.ipynb) | [BT3](BT3/README.md) | [Lưới](BT3/output/csv/grid_summary.csv) · [Đối chứng](BT3/output/csv/ablation_summary.csv) · [Test](BT3/output/csv/test_paired_summary.csv) · [Hội tụ](BT3/output/picture/07_em_convergence.png) · [Ma trận](BT3/output/picture/test_paired_confusion.png) |
| BT4 | [CLI](BT4/run.py) · [Mã lõi](BT4/src/) · [Notebook](BT4/notebooks/) | [BT4](BT4/README.md) · [Chạy tại buổi thi](BT4/QUICK_TEST.md) | [Lưới CV mở rộng](BT4/experiments/extended_states/ranking.csv) · [Mock](BT4/results/mock_cli/test_metrics.json) · [Test chính thức](BT4/results/test_official/test_metrics.json) · [Hội tụ](BT4/outputs/04_em/em.png) · [Ma trận validation](BT4/outputs/07_validation/confusion.png) |

## Tài liệu tham khảo

- L. R. Rabiner và R. W. Schafer, *Introduction to Digital Speech Processing*, 2008.
- L. R. Rabiner, *A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition*, 1989. Bản lưu trong [BT3/references](BT3/references/).
- Ninh Khánh Duy, tài liệu học phần *Phân tích phổ và nhận dạng tiếng nói*, Trường Đại học Bách khoa – Đại học Đà Nẵng.
