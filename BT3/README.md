# BT3 · Hướng dẫn chạy

[BT3.ipynb](BT3.ipynb) chạy từ WAV, quét lưới 27 cấu hình trên baseline rồi tái lập bốn phương án trên cùng 5 fold theo người nói. Bản chọn **PA2** dùng **toàn vùng giữ lại sau STE**. Kết quả được khóa bằng validation trước khi đọc bộ test đã dùng.

- [BT3.ipynb](BT3.ipynb) chứa mã, hình từng bước, bảng đối chứng và kết quả.
- [LyThuyet.md](LyThuyet.md) giải thích công thức và lý do chọn PA2.
- **output/csv/** chứa bảng đối chứng và tham số mô hình. **output/picture/** chứa hình PNG.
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
| [WAV 1 · 42FQT/e.wav](output/picture/slide_wav_01_42FQT_e.png) | Waveform và vùng giữ lại sau STE, MFCC + delta, điểm Forward và đường Viterbi |
| [WAV 2 · 38MDS/a.wav](output/picture/slide_wav_02_38MDS_a.png) | Bốn giai đoạn trên WAV thứ hai |
| [WAV 3 · 40MHS/u.wav](output/picture/slide_wav_03_40MHS_u.png) | Bốn giai đoạn trên WAV thứ ba |
| [Quy trình MFCC của một khung](output/picture/03_mfcc_one_frame.png) | Hamming, phổ công suất, Mel, log-Mel và DCT |
| [Hội tụ EM](output/picture/07_em_convergence.png) · [Ma trận test](output/picture/11_confusion.png) | Minh chứng huấn luyện và đánh giá |
| [Viterbi của 5 WAV](output/picture/12_viterbi_five_wavs.png) | Năm đường trạng thái theo danh sách seed 42 |

## Mục lục minh chứng khi báo cáo

[PowerPoint DUT](bao_cao/BT3_DUT_PA2.pptx) là tệp nguồn của [PDF](bao_cao/BT3_DUT_PA2.pdf). Để xuất lại, mở PPTX trong LibreOffice Impress và chọn xuất PDF. Các bảng bên dưới được notebook xuất lại từ WAV.

| Thầy hỏi gì | Mở ở đâu | Chỉ vào số liệu nào |
|---|---|---|
| Tham số nào đi từ train sang nhận dạng? | Slide 2 · [Sơ đồ ba luồng](output/picture/workflow_bt3.png) | Ngưỡng STE, thống kê Z và 5 HMM. Từ argmax rẽ hai nhánh sang Viterbi và đánh giá. |
| 27 cấu hình đã chạy như thế nào? | Bước 7, slide 14 · [Lưới](output/csv/grid_summary.csv) · [Từng fold](output/csv/grid_folds.csv) | 135 kết quả fold. Cấu hình thắng 26–3–1 đạt 120/140 trên baseline. |
| PA2 thay đổi bước nào? | Slide 4 · [Vùng trên cùng waveform](output/picture/validation_region_features.png) · [Số khung và biên](output/csv/validation_region_example.csv) | Hai vạch đứt là biên do STE chọn. Với 01MDA/a.wav, baseline dùng 9 khung và PA2 dùng 30 khung. Hai hàng đặc trưng phân biệt trước Z và sau Z. |
| PA2 sửa đúng ở đâu trên validation? | Slide 5 và 15 · [Bốn phương án](output/csv/ablation_summary.csv) · [Ghép cặp theo fold](output/csv/validation_paired_by_fold.csv) | 11 sửa đúng và 5 sai thêm. Số đúng tăng 6, trong đó fold 5 tăng 5. |
| Chuỗi dài và trạng thái cuối khác ra sao? | Slide 16 · [Hình phân bố](output/picture/validation_lengths_states.png) · [Từng WAV](output/csv/validation_wav_states.csv) | Trung vị 10 → 34 khung. Số đường kết ở S3 là 37 → 139 trong HMM của nhãn dự đoán, tính riêng theo phương án. |
| Có vùng nào dưới 25 ms? | Bước 3 · [Kiểm kê WAV thật](output/csv/mfcc_region_audit.csv) · [Kiểm tra code](output/csv/mfcc_frame_edge_checks.csv) | 0 vùng dưới 400 mẫu, nhỏ nhất 1.040 mẫu. Hamming theo số mẫu thực nếu vùng ngắn, sau đó đệm 0 cho FFT 512. |
| Thứ tự vector ảnh hưởng thế nào? | Slide 17 · [Phép thử xáo thứ tự](output/csv/validation_shuffle_summary.csv) | PA2 đúng thứ tự 126/140, xáo thứ tự 124/140, seed 4203. Đây là phép chẩn đoán trên HMM đã fit. |
| Test thay đổi bao nhiêu? | Slide 6 · [Ma trận đôi](output/picture/test_paired_confusion.png) · [Điểm Forward ghép cặp](output/csv/test_paired_predictions.csv) | Cùng 70 WAV đã dùng. 61 → 68 đúng, 8 sửa đúng, 1 sai thêm. |
| Ca sửa đúng và ca sai thêm là WAV nào? | Slide 11 và 13 · [Ca sửa đúng](output/picture/test_case_repaired.png) · [Ca sai thêm](output/picture/test_case_regressed.png) | 32MTP/i.wav từ /e/ thành /i/. 42FQT/e.wav từ /e/ thành /o/. Mỗi hình có điểm theo khung và hai đường trong các HMM của PA2. |
| Huấn luyện và thuật toán được kiểm tra thế nào? | Slide 8 · [Dừng EM](output/csv/em_stop_status.csv) · [EM theo phương án/fold](output/csv/ablation_em_models.csv) · [Đối chiếu 7 đường](output/csv/hmm_algorithm_checks.csv) | EM cuối chạy 3–5 cập nhật, cả 5 dừng theo dung sai. Forward, Viterbi và posterior khớp phép liệt kê. |
| Đủ năm WAV test ngẫu nhiên chưa? | Bước 9 · [Danh sách seed 42](output/csv/selected_test_wavs.csv) · [Năm đường Viterbi](output/picture/12_viterbi_five_wavs.png) | Năm WAV này được giữ riêng với hai ca ghép cặp phân tích. |
