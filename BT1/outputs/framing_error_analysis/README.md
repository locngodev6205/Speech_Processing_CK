# BT1 · Truy vết lỗi sau đổi framing

Cùng 70 WAV Test đã dùng trước đây. Cả ba NFFT đồng dự đoán. Giá trị dưới đây dùng NFFT 512.

## Sáu WAV còn sai

| WAV | Thật → dự đoán | d(thật) | d(dự đoán) |
|---|---|---:|---:|
| [34MQP/o.wav](</home/locngodev/Documents/Knowledge Lab/speech/CK/Dataset_vowels/NguyenAmKiemThu-16k/34MQP/o.wav>) | /o/ → /a/ | 84,72 | 73,95 |
| [35MMQ/a.wav](</home/locngodev/Documents/Knowledge Lab/speech/CK/Dataset_vowels/NguyenAmKiemThu-16k/35MMQ/a.wav>) | /a/ → /o/ | 88,05 | 47,68 |
| [35MMQ/i.wav](</home/locngodev/Documents/Knowledge Lab/speech/CK/Dataset_vowels/NguyenAmKiemThu-16k/35MMQ/i.wav>) | /i/ → /u/ | 62,74 | 42,44 |
| [39MTS/i.wav](</home/locngodev/Documents/Knowledge Lab/speech/CK/Dataset_vowels/NguyenAmKiemThu-16k/39MTS/i.wav>) | /i/ → /u/ | 65,51 | 57,13 |
| [42FQT/e.wav](</home/locngodev/Documents/Knowledge Lab/speech/CK/Dataset_vowels/NguyenAmKiemThu-16k/42FQT/e.wav>) | /e/ → /o/ | 106,77 | 95,43 |
| [42FQT/i.wav](</home/locngodev/Documents/Knowledge Lab/speech/CK/Dataset_vowels/NguyenAmKiemThu-16k/42FQT/i.wav>) | /i/ → /u/ | 120,99 | 90,66 |

## 42FQT/i.wav

Với cấu hình mới, hai khoảng cách là **120,99** tới /i/ và **90,66** tới /u/. Chênh lệch bình phương d(i)² − d(u)² khoảng **6420,02**. Đóng góp theo dải 0–500, 500–1000, 1000–2000, 2000–4000 và 4000–8000 Hz lần lượt **1454,32 / 4483,24 / 101,70 / 281,26 / 99,51**. Các dải đều nghiêng về /u/ trong phép so này. Vùng dưới 1 kHz góp khoảng 92,5% vào chênh lệch. Đây là số học của phổ và centroid, chưa đủ để quy kết nguyên nhân phát âm hay điều kiện thu. [Hình phân tích 42FQT](09_error_42FQT.png)

## Bốn WAV chuyển từ sai sang đúng

So khoảng cách tới nhãn thật và tới đối thủ cũ theo từng cấu hình. Vì hai độ dài cửa sổ tạo thang biên độ phổ khác nhau, đọc thứ tự và biên tương đối trong từng cấu hình. Để đối chiếu dịch chuyển giữa các dải, CSV còn có đóng góp bình phương chia cho bình phương tổng trọng số Hamming tương ứng. Việc đổi framing cập nhật đồng thời vector WAV và các centroid.

| WAV | Đối thủ cũ | Frame cũ → mới | d(thật) / d(đối thủ), cũ | d(thật) / d(đối thủ), mới | Dải đóng góp vào sự cải thiện |
|---|---|---:|---:|---:|---|
| [36MAQ/o.wav](</home/locngodev/Documents/Knowledge Lab/speech/CK/Dataset_vowels/NguyenAmKiemThu-16k/36MAQ/o.wav>) | /a/ | 8 → 38 | 175,24 / 172,90 | 61,05 / 79,41 | 1–2 kHz tạo cải thiện lớn nhất sau hiệu chỉnh cửa sổ. |
| [40MHS/o.wav](</home/locngodev/Documents/Knowledge Lab/speech/CK/Dataset_vowels/NguyenAmKiemThu-16k/40MHS/o.wav>) | /e/ | 6 → 29 | 201,84 / 201,49 | 82,76 / 87,38 | 2–4 kHz bù phần bất lợi ở 1–2 kHz. |
| [40MHS/u.wav](</home/locngodev/Documents/Knowledge Lab/speech/CK/Dataset_vowels/NguyenAmKiemThu-16k/40MHS/u.wav>) | /i/ | 7 → 33 | 218,92 / 206,36 | 86,87 / 89,35 | 2–4 kHz cải thiện nhiều nhất, bù phần 0–500 Hz vẫn nghiêng về /i/. |
| [41MVS/u.wav](</home/locngodev/Documents/Knowledge Lab/speech/CK/Dataset_vowels/NguyenAmKiemThu-16k/41MVS/u.wav>) | /i/ | 7 → 34 | 173,60 / 167,77 | 41,71 / 67,28 | 0–500 Hz và 2–4 kHz cải thiện rõ, biên tương đối đổi từ −1,71% sang +23,46%. |

[Khoảng cách và biên tương đối](comparison_512.csv) · [Đóng góp theo dải của hai cấu hình](bands_512.csv)
