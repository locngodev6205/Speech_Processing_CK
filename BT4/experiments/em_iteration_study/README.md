# Giới hạn EM 45 và 100

| Cấu hình | Giới hạn | CV | SD (đpt) | Hội tụ | Chạm giới hạn | Giảm | Fit 5 fold (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| S7_G2 | 45 | 83.08% | 10.12 | 206 | 47 | 7 | 494.72 |
| S7_G2 | 100 | 83.08% | 10.12 | 251 | 0 | 9 | 779.44 |
| S9_G1 | 45 | 83.37% | 9.64 | 218 | 41 | 1 | 750.56 |
| S9_G1 | 100 | 83.27% | 9.54 | 259 | 0 | 1 | 594.46 |

**Thay đổi dự đoán.** S9_G1 đổi 1 WAV (0 sai→đúng, 1 đúng→sai) · S7_G2 đổi 1 WAV (0 sai→đúng, 0 đúng→sai). [CSV đối chiếu](changed_predictions.csv).

Giới hạn là trần. hmmlearn dừng khi cải thiện nhỏ hơn tolerance hoặc đã tới trần, nên bước giảm cũng có thể kết thúc sớm. Các likelihood trong monitor là mục tiêu quan sát trước bước cập nhật của vòng, còn snapshot là tham số sau bước cập nhật. Mỗi đường trong hình EM dùng độ tăng trên mỗi frame, so với vòng 45 của chính từ đó. Bốn hình tham số dùng RMS của hiệu hai mảng tại hai giới hạn. Độ đổi variance phụ thuộc thang hệ số. Sự có mặt của prior có thể tạo giảm likelihood quan sát, nhưng chưa cô lập nguyên nhân của mỗi bước giảm.
