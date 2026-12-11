
## Kết quả Test chính thức

Bộ 52 GMM-HMM **S9_G1** đã huấn luyện lại trên toàn bộ Train đạt **196/260 (75,38%)** trên tập Test của giảng viên. Tập Test gồm 5 người nói U, V, X, Y và Z, mỗi người 52 WAV. Chương trình đọc và chấm đủ 260 WAV có nhãn hợp lệ. Có 64 dự đoán sai.

| Người nói | Đúng / tổng |
| --- | ---: |
| U | 38 / 52 |
| V | 51 / 52 |
| X | 38 / 52 |
| Y | 32 / 52 |
| Z | 37 / 52 |

Hai cặp nhầm nhiều nhất là **O → To** và **Tới → Tươi**, mỗi cặp 3 WAV. Kết quả **83,37%** là CV ngoài fold trên Train. Kết quả **86,06%** là lần chạy Mock trên fold 1.

- [Nhãn thật và dự đoán từng WAV](test_predictions.csv)
- [Độ chính xác theo người nói](test_accuracy_by_speaker.csv)
- [Ma trận nhầm lẫn 52 × 52](test_confusion.png) và [dữ liệu ma trận](test_confusion.csv)
- [Đường Viterbi của 5 WAV chọn ngẫu nhiên với seed 42](viterbi_5_samples.png) và [trạng thái theo khung](viterbi_5_samples.csv)

Chạy lại từ thư mục `BT4` bằng bộ mô hình mặc định đã khóa.

```bash
python run.py --phase test --data /duong/dan/den/Test --out /duong/dan/ghi/ket-qua
```

Nguồn WAV là [thư mục Test của giảng viên](https://drive.google.com/drive/folders/1JXh4pfr2ut0nKWcduJqNBWIPuE7AzlFq).
