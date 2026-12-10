# Truy vết sáu lỗi BT1 ở NFFT 512

Phân tích hồi cứu trên 70 WAV Test đã từng được sử dụng. Kết quả chính thức là **64/70 đúng (91,43%)**. Cấu hình giữ 1/3 giữa, chuẩn hóa RMS, khung FFT 10 ms (160 mẫu), bước 2,5 ms (40 mẫu), overlap 75%, Hamming và Nearest Centroid với Euclidean. Phân đoạn Lab dùng khung 30 ms, bước 10 ms và T = mean(E)/2. Mã phân tích tái tạo đặc trưng từ WAV, đối chiếu năm centroid với tệp lưu, rồi kiểm tra từng dự đoán và khoảng cách của cả 70 file dựa trên CSV chính thức. Các đối chứng sau phục vụ phân tích hồi cứu. [CSV dự đoán](../predictions_512.csv) · [Centroid đã lưu](../centroids.npz) · [Kết quả kiểm chứng](validation.json)

## Sáu WAV gốc và năm khoảng cách

Δd = d(nhãn thật) − d(nhãn dự đoán). Khoảng cách tính trên đủ 512 thành phần FFT hai phía. Dương nghĩa là centroid nhãn sai gần hơn.

| Hướng | WAV gốc | Người nói | d(/a/) | d(/e/) | d(/i/) | d(/o/) | d(/u/) | Δd |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| /a/ → /o/ | [35MMQ/a.wav](../../../Dataset_vowels/NguyenAmKiemThu-16k/35MMQ/a.wav) | 35MMQ | 88,05 | 87,81 | 154,25 | 47,68 | 142,23 | 40,37 |
| /e/ → /o/ | [42FQT/e.wav](../../../Dataset_vowels/NguyenAmKiemThu-16k/42FQT/e.wav) | 42FQT | 125,55 | 106,77 | 190,98 | 95,43 | 174,37 | 11,33 |
| /i/ → /u/ | [35MMQ/i.wav](../../../Dataset_vowels/NguyenAmKiemThu-16k/35MMQ/i.wav) | 35MMQ | 179,02 | 150,31 | 62,74 | 176,61 | 42,44 | 20,31 |
| /i/ → /u/ | [39MTS/i.wav](../../../Dataset_vowels/NguyenAmKiemThu-16k/39MTS/i.wav) | 39MTS | 188,32 | 163,16 | 65,51 | 187,73 | 57,13 | 8,38 |
| /i/ → /u/ | [42FQT/i.wav](../../../Dataset_vowels/NguyenAmKiemThu-16k/42FQT/i.wav) | 42FQT | 164,94 | 128,00 | 120,99 | 151,74 | 90,66 | 30,33 |
| /o/ → /a/ | [34MQP/o.wav](../../../Dataset_vowels/NguyenAmKiemThu-16k/34MQP/o.wav) | 34MQP | 73,95 | 123,06 | 176,54 | 84,72 | 181,59 | 10,76 |

## Kết quả theo công đoạn

- **Phân đoạn.** Tất cả tâm khung năng lượng nằm trong 1/3 giữa đều qua T, với giá trị nhỏ nhất tại các tâm này của mỗi WAV nằm trong khoảng 3,98–7,85 lần T. Tỷ lệ hữu thanh ước lượng khoảng 96–100%. Waveform của sáu file đặt vùng giữa trong phần hữu thanh, kể cả 39MTS/i.wav có biên độ suy giảm đáng kể theo thời gian. Giữ nguyên độ dài đoạn và dịch −20, −10, +10, +20 ms vẫn cho cùng nhãn sai ở cả sáu. Kết quả thu hẹp giả thuyết lấy nhầm khoảng lặng hoặc lệch vài chục mili giây. Muốn đánh giá mất thông tin ở vùng biên cần mốc nguyên âm gán tay. [Tọa độ, RMS và ngưỡng theo WAV](six_errors.csv) · [Từng khung FFT](fft_frames.csv) · [Dịch đoạn giữa](middle_shift.csv)
- **Phổ và dải tần.** Đóng góp ở một bin k là (x[k]−C_thật[k])² − (x[k]−C_dự_đoán[k])². Các dải của |f| gom cả hai phía và chỉ tính DC/Nyquist một lần. Tổng năm dải bằng Δ bình phương. Bỏ riêng từng dải khỏi cả năm khoảng cách cho thấy 39MTS/i.wav đổi về /i/ khi bỏ dải 2–4 kHz. [Theo bin](fft_bin_contributions.csv) · [Theo dải](frequency_bands.csv) · [Bỏ từng dải](band_ablation.csv)
- **Phổ chi tiết và cao độ.** Đường bao cepstrum ở cả ba mức cutoff đưa ba WAV về đúng nhãn. Tái tổng hợp TD-PSOLA ở hệ số 1,0 giữ nhãn sai cho cả sáu. Khi tăng cao độ 20%, riêng 42FQT/i.wav đổi từ /u/ sang /e/. Kết quả chứng minh độ nhạy với biểu diễn phổ và với phép biến đổi cao độ, vốn có thể đồng thời đổi các hài và đường bao. [Đường bao](envelope_control.csv) · [Đối chứng cao độ](pitch_control.csv)
- **Mẫu Train và centroid.** Mẫu Train gần nhất đúng nhãn ở 42FQT/e.wav và 34MQP/o.wav. Trong LOSO tách theo người nói trên Train, Nearest Centroid đúng **128/140** và 1-NN đúng **123/140**. Riêng /i/ → /u/ xuất hiện ba lần với centroid và hai lần với 1-NN. Đây là bằng chứng chồng lấn lân cận dưới biểu diễn FFT/Euclidean. Các khoảng cách và kết quả xếp hạng đều tính ở 512 chiều. PCA khớp chỉ trên Train để minh họa hai chiều. [Khoảng cách Train](train_neighbors.csv) · [LOSO từng WAV](train_loso_overlap.csv) · [PCA](figures/train-pca.svg)

## Hồ sơ từng WAV

Thứ tự các dải trong hồ sơ là 0–0,5 / 0,5–1 / 1–2 / 2–4 / 4–8 kHz. Dương nghĩa là dải nghiêng về nhãn dự đoán sai. Các mẫu đối chiếu gồm WAV cùng người nói thuộc lớp bị dự đoán, một WAV Test đúng cho mỗi nhãn và mẫu Train gần nhất của mỗi nhãn. Các WAV Test đúng được chọn theo khoảng cách FFT với file lỗi. Mẫu đối chiếu nhãn dự đoán lấy từ người khác nếu mẫu Test đúng gần nhất trùng với người đang xét. Dấu “—” biểu thị phép đo âm học chưa qua kiểm tra.


### 35MMQ a

**/a/ → /o/** · [WAV gốc](../../../Dataset_vowels/NguyenAmKiemThu-16k/35MMQ/a.wav) · [Vùng phát hiện](audio/official512/35MMQ_a_vowel.wav) · [Đoạn 1/3 giữa](audio/official512/35MMQ_a_middle.wav) · [Waveform, ngưỡng, khung và FFT](figures/35MMQ_a-trace.png) · [Hài, formant, đường bao và Train](figures/35MMQ_a-acoustics.png)

Vùng phát hiện **630,00–930,00 ms**, đoạn giữa **730,00–830,00 ms**, 37 khung FFT. **10/10** tâm khung năng lượng qua ngưỡng, E/T tối thiểu **7,85**. Đóng góp Δ bình phương lần lượt **+2 / +2.106 / +3.220 / +164 / -12**.

Đường bao ở cả ba mức cho /a/, trong khi mẫu Train gần nhất theo phổ gốc là /o/. Dải 1–2 kHz góp dương lớn nhất. F2 ước lượng 1.211 Hz, dưới khoảng tứ phân vị /a/ trên các mẫu Train được đo ổn định (1.405–1.507 Hz) và nằm giữa /o/ cùng người nói (1.061 Hz) với /a/ đối chiếu được nhận đúng (1.387 Hz). F0 của hai WAV cùng người nói gần nhau (112/110 Hz). Có bằng chứng về F2 thấp ở đoạn đang xét và về độ nhạy với chi tiết phổ. Chưa xác định được nguồn gốc của F2 thấp hay vai trò riêng của cách phát âm.

| Mẫu so sánh | WAV | F0 (Hz) | F1 (Hz) | F2 (Hz) |
| --- | --- | ---: | ---: | ---: |
| WAV sai | [35MMQ/a.wav](../../../Dataset_vowels/NguyenAmKiemThu-16k/35MMQ/a.wav) | 112 | 778 | 1211 |
| Cùng người nói | [35MMQ/o.wav](../../../Dataset_vowels/NguyenAmKiemThu-16k/35MMQ/o.wav) | 110 | 700 | 1061 |
| Test đúng – nhãn thật | [32MTP/a.wav](../../../Dataset_vowels/NguyenAmKiemThu-16k/32MTP/a.wav) | 124 | 849 | 1387 |
| Test đúng – nhãn dự đoán | [43MNT/o.wav](../../../Dataset_vowels/NguyenAmKiemThu-16k/43MNT/o.wav) | 118 | 759 | 1112 |
| Train gần nhất – nhãn thật | [27MCM/a.wav](../../../Dataset_vowels/NguyenAmHuanLuyen-16k/27MCM/a.wav) | 109 | 793 | 1337 |
| Train gần nhất – nhãn dự đoán | [15MMH/o.wav](../../../Dataset_vowels/NguyenAmHuanLuyen-16k/15MMH/o.wav) | 111 | 740 | 1126 |

### 42FQT e

**/e/ → /o/** · [WAV gốc](../../../Dataset_vowels/NguyenAmKiemThu-16k/42FQT/e.wav) · [Vùng phát hiện](audio/official512/42FQT_e_vowel.wav) · [Đoạn 1/3 giữa](audio/official512/42FQT_e_middle.wav) · [Waveform, ngưỡng, khung và FFT](figures/42FQT_e-trace.png) · [Hài, formant, đường bao và Train](figures/42FQT_e-acoustics.png)

Vùng phát hiện **270,00–550,00 ms**, đoạn giữa **363,31–456,62 ms**, 34 khung FFT. **10/10** tâm khung năng lượng qua ngưỡng, E/T tối thiểu **6,92**. Đóng góp Δ bình phương lần lượt **+470 / +27 / +590 / +943 / +260**.

Mẫu Train gần nhất thuộc /e/ (63,32), gần hơn mẫu /o/ Train gần nhất (73,55). Centroid bỏ lỡ mẫu lân cận đúng lớp. Dải 2–4 kHz góp lớn nhất, cả năm dải đều nghiêng /o/ và bỏ bất kỳ dải nào vẫn ra /o/. Đường bao cũng chọn /o/. F0 của file và mẫu /e/ Train gần nhất gần bằng nhau (246/247 Hz), nhưng F1/F2 chưa ổn định ở cả hai. Giới hạn của đại diện lớp được quan sát trực tiếp. Nguyên nhân âm học gốc chưa xác định.

| Mẫu so sánh | WAV | F0 (Hz) | F1 (Hz) | F2 (Hz) |
| --- | --- | ---: | ---: | ---: |
| WAV sai | [42FQT/e.wav](../../../Dataset_vowels/NguyenAmKiemThu-16k/42FQT/e.wav) | 246 | — | — |
| Cùng người nói | [42FQT/o.wav](../../../Dataset_vowels/NguyenAmKiemThu-16k/42FQT/o.wav) | 236 | 867 | 1174 |
| Test đúng – nhãn thật | [39MTS/e.wav](../../../Dataset_vowels/NguyenAmKiemThu-16k/39MTS/e.wav) | 140 | 796 | — |
| Test đúng – nhãn dự đoán | [43MNT/o.wav](../../../Dataset_vowels/NguyenAmKiemThu-16k/43MNT/o.wav) | 118 | 759 | 1112 |
| Train gần nhất – nhãn thật | [16FTH/e.wav](../../../Dataset_vowels/NguyenAmHuanLuyen-16k/16FTH/e.wav) | 247 | — | — |
| Train gần nhất – nhãn dự đoán | [27MCM/o.wav](../../../Dataset_vowels/NguyenAmHuanLuyen-16k/27MCM/o.wav) | 114 | 721 | 941 |

### 35MMQ i

**/i/ → /u/** · [WAV gốc](../../../Dataset_vowels/NguyenAmKiemThu-16k/35MMQ/i.wav) · [Vùng phát hiện](audio/official512/35MMQ_i_vowel.wav) · [Đoạn 1/3 giữa](audio/official512/35MMQ_i_middle.wav) · [Waveform, ngưỡng, khung và FFT](figures/35MMQ_i-trace.png) · [Hài, formant, đường bao và Train](figures/35MMQ_i-acoustics.png)

Vùng phát hiện **710,00–980,00 ms**, đoạn giữa **800,00–890,00 ms**, 33 khung FFT. **9/9** tâm khung năng lượng qua ngưỡng, E/T tối thiểu **7,67**. Đóng góp Δ bình phương lần lượt **+1.473 / -420 / +46 / +934 / +104**.

Dải dưới 500 Hz góp nghiêng /u/ mạnh nhất, còn 0,5–1 kHz nghiêng /i/. Đường bao ở cả ba mức cho /i/. Các mẫu /i/ và /u/ Train gần nhất đều từ 15MMH và có F0 gần file lỗi (khoảng 112 Hz), nhưng /u/ vẫn gần hơn trong FFT. Formant có ít khung đạt điều kiện ở mọi trần LPC. Đã kiểm chứng vai trò của cách biểu diễn phổ. Bằng chứng chưa đủ để quy lỗi cho F0 hoặc cho cách phát âm.

| Mẫu so sánh | WAV | F0 (Hz) | F1 (Hz) | F2 (Hz) |
| --- | --- | ---: | ---: | ---: |
| WAV sai | [35MMQ/i.wav](../../../Dataset_vowels/NguyenAmKiemThu-16k/35MMQ/i.wav) | 112 | — | — |
| Cùng người nói | [35MMQ/u.wav](../../../Dataset_vowels/NguyenAmKiemThu-16k/35MMQ/u.wav) | 115 | 467 | 838 |
| Test đúng – nhãn thật | [33MHP/i.wav](../../../Dataset_vowels/NguyenAmKiemThu-16k/33MHP/i.wav) | 118 | 514 | 2137 |
| Test đúng – nhãn dự đoán | [39MTS/u.wav](../../../Dataset_vowels/NguyenAmKiemThu-16k/39MTS/u.wav) | 148 | 461 | 885 |
| Train gần nhất – nhãn thật | [15MMH/i.wav](../../../Dataset_vowels/NguyenAmHuanLuyen-16k/15MMH/i.wav) | 113 | — | — |
| Train gần nhất – nhãn dự đoán | [15MMH/u.wav](../../../Dataset_vowels/NguyenAmHuanLuyen-16k/15MMH/u.wav) | 112 | — | — |

### 39MTS i

**/i/ → /u/** · [WAV gốc](../../../Dataset_vowels/NguyenAmKiemThu-16k/39MTS/i.wav) · [Vùng phát hiện](audio/official512/39MTS_i_vowel.wav) · [Đoạn 1/3 giữa](audio/official512/39MTS_i_middle.wav) · [Waveform, ngưỡng, khung và FFT](figures/39MTS_i-trace.png) · [Hài, formant, đường bao và Train](figures/39MTS_i-acoustics.png)

Vùng phát hiện **520,00–770,00 ms**, đoạn giữa **603,31–686,62 ms**, 30 khung FFT. **9/9** tâm khung năng lượng qua ngưỡng, E/T tối thiểu **3,98**. Đóng góp Δ bình phương lần lượt **+907 / -1.751 / +83 / +1.630 / +160**.

Dải 2–4 kHz góp khoảng +1.630, còn 0,5–1 kHz góp −1.751. Bỏ 2–4 kHz khỏi khoảng cách tới cả năm centroid đưa nhãn về /i/. Dịch đoạn giữa +20 ms làm Δd từ 8,38 xuống 2,01, nhãn vẫn /u/. Waveform có biên độ suy giảm, các tâm khung trong đoạn vẫn trên T và tỷ lệ hữu thanh khoảng 96%. Đường bao cho /o/ ở cả ba mức. Xác nhận được tác động của dải 2–4 kHz và độ nhạy của biên quyết định theo vị trí. F1/F2 dao động, chưa xác định được nguyên nhân âm học gốc.

| Mẫu so sánh | WAV | F0 (Hz) | F1 (Hz) | F2 (Hz) |
| --- | --- | ---: | ---: | ---: |
| WAV sai | [39MTS/i.wav](../../../Dataset_vowels/NguyenAmKiemThu-16k/39MTS/i.wav) | 143 | — | — |
| Cùng người nói | [39MTS/u.wav](../../../Dataset_vowels/NguyenAmKiemThu-16k/39MTS/u.wav) | 148 | 461 | 885 |
| Test đúng – nhãn thật | [37MDS/i.wav](../../../Dataset_vowels/NguyenAmKiemThu-16k/37MDS/i.wav) | 122 | 431 | — |
| Test đúng – nhãn dự đoán | [35MMQ/u.wav](../../../Dataset_vowels/NguyenAmKiemThu-16k/35MMQ/u.wav) | 115 | 467 | 838 |
| Train gần nhất – nhãn thật | [15MMH/i.wav](../../../Dataset_vowels/NguyenAmHuanLuyen-16k/15MMH/i.wav) | 113 | — | — |
| Train gần nhất – nhãn dự đoán | [11MVD/u.wav](../../../Dataset_vowels/NguyenAmHuanLuyen-16k/11MVD/u.wav) | — | 452 | 864 |

### 42FQT i

**/i/ → /u/** · [WAV gốc](../../../Dataset_vowels/NguyenAmKiemThu-16k/42FQT/i.wav) · [Vùng phát hiện](audio/official512/42FQT_i_vowel.wav) · [Đoạn 1/3 giữa](audio/official512/42FQT_i_middle.wav) · [Waveform, ngưỡng, khung và FFT](figures/42FQT_i-trace.png) · [Hài, formant, đường bao và Train](figures/42FQT_i-acoustics.png)

Vùng phát hiện **270,00–610,00 ms**, đoạn giữa **383,31–496,62 ms**, 42 khung FFT. **12/12** tâm khung năng lượng qua ngưỡng, E/T tối thiểu **6,40**. Đóng góp Δ bình phương lần lượt **+1.454 / +4.483 / +102 / +281 / +100**.

Dải 0,5–1 kHz góp khoảng +4.483, bằng 69,8% của Δ bình phương 6.420. Tại 500 Hz, độ lớn của WAV, centroid /i/ và centroid /u/ lần lượt khoảng 49,3 / 23,4 / 32,3. Tại 750 Hz lần lượt là 28,7 / 7,4 / 16,2. Hai vị trí gần bội hai và ba của F0 ≈ 252 Hz, phù hợp với cấu trúc hài trong đồ thị 50 ms. Bỏ riêng 0,5–1 kHz vẫn ra /u/. /u/ cùng người nói và 16FTH/i.wav đều có F0 khoảng 250 Hz. Tăng F0 tổng hợp lên khoảng 302 Hz đổi nhãn sang /e/, còn đường bao ở cả ba mức cho /i/. F2 ứng viên khoảng 922 Hz ở trần 4,5 kHz và khoảng 2.997 Hz ở trần 6 kHz, nên chưa gán F1/F2 của WAV này. Có bằng chứng về độ nhạy với chi tiết phổ và tái tổng hợp cao độ. Vai trò riêng của F0, cộng hưởng và cách phát âm chưa tách được.

| Mẫu so sánh | WAV | F0 (Hz) | F1 (Hz) | F2 (Hz) |
| --- | --- | ---: | ---: | ---: |
| WAV sai | [42FQT/i.wav](../../../Dataset_vowels/NguyenAmKiemThu-16k/42FQT/i.wav) | 252 | — | — |
| Cùng người nói | [42FQT/u.wav](../../../Dataset_vowels/NguyenAmKiemThu-16k/42FQT/u.wav) | 250 | 530 | 870 |
| Test đúng – nhãn thật | [33MHP/i.wav](../../../Dataset_vowels/NguyenAmKiemThu-16k/33MHP/i.wav) | 118 | 514 | 2137 |
| Test đúng – nhãn dự đoán | [36MAQ/u.wav](../../../Dataset_vowels/NguyenAmKiemThu-16k/36MAQ/u.wav) | 125 | — | — |
| Train gần nhất – nhãn thật | [16FTH/i.wav](../../../Dataset_vowels/NguyenAmHuanLuyen-16k/16FTH/i.wav) | 250 | 590 | — |
| Train gần nhất – nhãn dự đoán | [02FVA/u.wav](../../../Dataset_vowels/NguyenAmHuanLuyen-16k/02FVA/u.wav) | 241 | 524 | 920 |

### 34MQP o

**/o/ → /a/** · [WAV gốc](../../../Dataset_vowels/NguyenAmKiemThu-16k/34MQP/o.wav) · [Vùng phát hiện](audio/official512/34MQP_o_vowel.wav) · [Đoạn 1/3 giữa](audio/official512/34MQP_o_middle.wav) · [Waveform, ngưỡng, khung và FFT](figures/34MQP_o-trace.png) · [Hài, formant, đường bao và Train](figures/34MQP_o-acoustics.png)

Vùng phát hiện **530,00–830,00 ms**, đoạn giữa **630,00–730,00 ms**, 37 khung FFT. **10/10** tâm khung năng lượng qua ngưỡng, E/T tối thiểu **7,34**. Đóng góp Δ bình phương lần lượt **-8 / +710 / +658 / +344 / +3**.

Mẫu Train gần nhất thuộc /o/ (64,76), còn centroid /a/ gần hơn centroid /o/. Hai dải 0,5–1 và 1–2 kHz gây lệch mạnh nhất. Bỏ riêng từng dải vẫn ra /a/. F1/F2 ước lượng 875/1.265 Hz. F2 trên khoảng tứ phân vị /o/ Train đo ổn định (1.021–1.156 Hz) và gần F2 của mẫu /a/ Train gần nhất (1.282 Hz), nhưng thấp hơn /a/ cùng người nói (1.538 Hz). Đường bao chọn /e/. Đã kiểm chứng giới hạn của centroid trong ca này, còn nguyên nhân của đặc điểm âm học chưa xác định.

| Mẫu so sánh | WAV | F0 (Hz) | F1 (Hz) | F2 (Hz) |
| --- | --- | ---: | ---: | ---: |
| WAV sai | [34MQP/o.wav](../../../Dataset_vowels/NguyenAmKiemThu-16k/34MQP/o.wav) | 107 | 875 | 1265 |
| Cùng người nói | [34MQP/a.wav](../../../Dataset_vowels/NguyenAmKiemThu-16k/34MQP/a.wav) | 109 | — | 1538 |
| Test đúng – nhãn thật | [36MAQ/o.wav](../../../Dataset_vowels/NguyenAmKiemThu-16k/36MAQ/o.wav) | 120 | — | 1186 |
| Test đúng – nhãn dự đoán | [32MTP/a.wav](../../../Dataset_vowels/NguyenAmKiemThu-16k/32MTP/a.wav) | 124 | 849 | 1387 |
| Train gần nhất – nhãn thật | [17MTH/o.wav](../../../Dataset_vowels/NguyenAmHuanLuyen-16k/17MTH/o.wav) | 144 | 811 | 1182 |
| Train gần nhất – nhãn dự đoán | [05MVB/a.wav](../../../Dataset_vowels/NguyenAmHuanLuyen-16k/05MVB/a.wav) | 135 | 857 | 1282 |

## Phương pháp và giới hạn

F0 đo bằng tự tương quan trong Praat 6.4.06 trên toàn WAV, bước 5 ms, hai sàn 60 và 90 Hz, trần 600 Hz. Dùng các tâm đo trong 1/3 giữa. Điều kiện giữ F0 là ít nhất năm khung, từ 70% hữu thanh, hai trung vị lệch không quá 10% và IQR ở sàn 60 Hz không quá 12% trung vị. Hình chi tiết đối chiếu bội F0 với phổ Hann 50 ms quanh tâm đoạn. [Boersma (1993)](https://fon.hum.uva.nl/archive/1993/1993-ifaproc17-Boersma.pdf) · [F0 theo sàn](pitch_f0.csv)

F1/F2 dùng LPC Burg trong Praat, tối đa năm formant, pre-emphasis 50 Hz, cửa sổ hiệu dụng 25 ms (hỗ trợ khoảng 50 ms), bước 5 ms. Tâm khung đo nằm trong 1/3 giữa và cách biên vùng nguyên âm ít nhất 25 ms. Cùng bộ trần 4.500/5.000/5.500/6.000 Hz dùng cho mọi WAV. Sàng lọc F1 150–1.300 Hz, F2 cao hơn F1 ít nhất 180 Hz và tối đa 3.800 Hz, băng thông F1/F2 tối đa 500/700 Hz. Một trần được xét khi có ít nhất năm khung và từ 70% khung hợp lệ. Báo giá trị khi có ít nhất ba trần đạt và trung vị giữa các trần dao động không quá 100/220 Hz (F1/F2), cùng IQR trong mỗi trần không quá 100/160 Hz. Các ngưỡng này phục vụ kiểm tra độ ổn định và có thể bỏ cả phép đo đúng. Formant là cộng hưởng ước lượng qua mô hình đường bao. Đỉnh trong phổ 50 ms có thể thuộc cấu trúc hài. Thống kê Train chỉ tính trên các kết quả qua sàng lọc. [Praat Burg](https://praat.org/manual/Sound__To_Formant__burg____.html) · [Theo trần LPC](burg_formants.csv) · [Thống kê Train](train_acoustics.csv)

Đối chứng đường bao lấy log độ lớn vector FFT trung bình của từng WAV, IFFT thành cepstrum thực, giữ đối xứng |q| ≤ 1,5 / 2,0 / 2,5 ms rồi FFT để tái tạo đường bao log. Dùng 140 WAV Train tính centroid đường bao riêng ở từng mức. Khoảng cách trong không gian log-phổ khác đơn vị so với FFT gốc. Hình vẽ trừ đỉnh từng đường bao để so hình dạng, phép tính khoảng cách dùng vector chưa trừ đỉnh. [Kishore Prahallad, slide 37–38](../../../Tai%20lieu%20tham%20khao/Spectrogram-Cepstrum-and%20Mel-Frequency%20Analysis_CMU.pdf)

Đối chứng cao độ dùng Praat TD-PSOLA, hệ số 0,8 / 1,0 / 1,2, giữ thời lượng và vị trí khung FFT, trừ DC và tính lại RMS trên cùng đoạn giữa. Hệ số 1,0 đo ảnh hưởng tự thân của tái tổng hợp. Một số WAV tổng hợp thiếu F0 qua kiểm tra. Phép tái tổng hợp cũng có thể đổi đường bao hay biên độ hài. [Praat TD-PSOLA](https://praat.org/manual/overlap-add.html) · [Kết quả từng lượt](pitch_control.csv)

Bộ dữ liệu thiếu đo lặp, gán biên bằng tay và đánh giá phát âm độc lập. Những khác biệt quan sát được có thể liên quan tới cách phát âm, đặc điểm người nói hoặc thu âm. MFCC và nhiều đại diện lớp qua K-means là các hướng thí nghiệm cần đánh giá riêng.

## Mã và tài liệu tham khảo

Từ thư mục BT1, chạy **python outputs/error_analysis/analyze_six.py** với NumPy, SciPy, Matplotlib và lệnh Praat trên PATH. Dùng đối số **--out** để chạy lại vào thư mục riêng. WAV cắt dùng PCM gốc trong **audio/official512/**. [Mã phân tích](analyze_six.py) · [Vẽ hình](plot_six.py) · [Đo Praat](measure.praat) · [Tái tổng hợp](shift_pitch.praat)

- Phạm Đức Thiện (2021), *Phân tích formant các nguyên âm của nhiều người nói ứng dụng xử lý đồng hình*, mục 2.1, Hình 2.1 trang in 20, mục 3.4 trang in 35 và mục 3.7.2 trang in 52. Tham khảo về cộng hưởng, đối chiếu đường bao và hạn chế của chọn đỉnh tự động. [Luận văn](../../../Tai%20lieu%20tham%20khao/Lu%E1%BA%ADn%20v%C4%83n_PH%C3%82N%20T%C3%8DCH%20FORMANT%20C%C3%81C%20NGUY%C3%8AN%20%C3%82M_P%C4%90Thi%E1%BB%87n_2021.pdf)
- Kishore Prahallad (CMU/IIIT Hyderabad), *Spectrogram, Cepstrum and Mel-Frequency Analysis*, slide 26–30 và 36–38. Tham khảo về phần chi tiết phổ và đường bao sau liftering. [Tài liệu CMU](../../../Tai%20lieu%20tham%20khao/Spectrogram-Cepstrum-and%20Mel-Frequency%20Analysis_CMU.pdf)
- Paul Boersma (1993), *Accurate short-term analysis of the fundamental frequency and the harmonics-to-noise ratio of a sampled sound*. [Bài nghiên cứu](https://fon.hum.uva.nl/archive/1993/1993-ifaproc17-Boersma.pdf)
- Paul Boersma và David Weenink, tài liệu kỹ thuật Praat. [Formant Burg](https://praat.org/manual/Sound__To_Formant__burg____.html) · [Tái tổng hợp overlap-add](https://praat.org/manual/overlap-add.html)
