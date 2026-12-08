# BT3 · Hướng dẫn chạy

Bản đóng gói dùng **PA2** theo kết quả của [bt3_ablation.ipynb](../bt3_ablation.ipynb). PA2 tính MFCC trên toàn đoạn có tiếng sau STE. Cách trình bày hình minh chứng tham khảo [bt3.ipynb](../bt3.ipynb), từ đọc WAV đến giải mã Viterbi.

- [BT3.ipynb](BT3.ipynb) chứa mã, hình từng bước, bảng đối chứng và kết quả.
- [LyThuyet.md](LyThuyet.md) giải thích công thức và lý do chọn PA2.
- **output/csv/** chứa bảng và tham số mô hình, **output/picture/** chứa hình PNG của PA2.
- **references/** chứa bốn PDF tham khảo cho phần ablation. Liên kết đề và slide HMM nằm ở đầu notebook.

## Chuẩn bị và chạy

Dữ liệu WAV ở cùng cấp với thư mục **BT3**, trong **Dataset_vowels/NguyenAmHuanLuyen-16k** và **Dataset_vowels/NguyenAmKiemThu-16k**. Mỗi thư mục gồm các thư mục con theo mã người nói, với năm tệp a.wav, e.wav, i.wav, o.wav và u.wav. Nếu đặt dữ liệu ở nơi khác, hãy đặt biến môi trường **BT3_DATASET_DIR** thành đường dẫn tuyệt đối tới thư mục Dataset_vowels trước khi mở kernel.

1. Nếu còn thiếu gói, chạy lệnh sau từ thư mục **BT3**:

   ```bash
   ../../../.venv/bin/python -m pip install -r requirements.txt
   ```

2. Mở **BT3.ipynb** bằng VS Code. Chọn kernel **../../../.venv/bin/python**.
3. Bấm **Run All**. Notebook chạy validation trước khi đọc test và ghi kết quả vào **output/**.
4. Xem mục **Ảnh minh họa gọn để đưa lên slide** ở sau Bước 9.

## Ảnh để đưa lên slide

| Ảnh | Nội dung |
|---|---|
| [WAV 1 · 42FQT/e.wav](output/picture/slide_wav_01_42FQT_e.png) | Waveform và vùng STE, MFCC + delta, điểm Forward và đường Viterbi |
| [WAV 2 · 38MDS/a.wav](output/picture/slide_wav_02_38MDS_a.png) | Bốn giai đoạn trên WAV thứ hai |
| [WAV 3 · 40MHS/u.wav](output/picture/slide_wav_03_40MHS_u.png) | Bốn giai đoạn trên WAV thứ ba |
| [Quy trình MFCC của một khung](output/picture/03_mfcc_one_frame.png) | Hamming, phổ công suất, Mel, log-Mel và DCT |
| [Hội tụ EM](output/picture/07_em_convergence.png) · [Ma trận test](output/picture/11_confusion.png) | Minh chứng huấn luyện và đánh giá |
| [Viterbi của 5 WAV](output/picture/12_viterbi_five_wavs.png) | Năm đường trạng thái theo danh sách seed 42 |

Bảng đối chứng bốn phương án trên năm fold và biểu đồ chọn PA2 nằm ở **Bước 7**. Bảng test của baseline và PA2 nằm ở **Bước 8**.
