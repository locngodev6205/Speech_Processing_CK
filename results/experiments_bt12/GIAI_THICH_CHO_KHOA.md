# Từ một file WAV đến quyết định giữ hoặc bỏ cải tiến

**Bắt đầu bằng một câu hỏi.** Tại sao `08MLD/u.wav` có nhãn thật /u/ mà máy chọn /i/? Mở [hình hai WAV](audit/fft_512.png) và [bảng khoảng cách](trace_validation.csv). Đọc các dòng `08MLD/u.wav` theo thứ tự dưới đây. WAV này thuộc fold 1. Khi nhận dạng nó, chương trình đã học từ 21 người khác. Nhãn thật chỉ dùng chấm sau khi dự đoán.

## 1. Đi theo tín hiệu

1. `read_wav` đọc từng mẫu PCM16, chia 32768 để thành số thực. Tần số 16.000 Hz nghĩa là 16 mẫu mỗi mili giây. Ví dụ mẫu 10.720 nằm tại 0,670 s. [Mã phân đoạn](../../speech_processing/segmentation.py)
2. `find_vowel` xét các cửa sổ 400 mẫu, trượt 160 mẫu. STE là tổng bình phương mẫu trong khung. Lấy phân vị 95 của dãy STE rồi nhân với 10^(−18/10), xấp xỉ 0,01585. Gom các khung đạt ngưỡng, cho phép tối đa 3 khung hụt liên tiếp. Chọn cụm có ít nhất 5 khung đạt và có tổng STE của các khung đạt lớn nhất. Đây là cách nhóm triển khai ý tưởng năng lượng ngắn hạn đã học. [Chapter 6](https://drive.google.com/file/d/1IqGqaGZjy67jog3MoqzsOGJkBriBPQXx/view)
3. Với WAV này, hai biên theo chỉ số mẫu là [10720, 15120). Vùng giữa là [12186, 13653), dài 1.467 mẫu. Giữ được `1 + floor((1467 − 400)/160) = 7` khung đủ dài. RMS vùng giữa là 0,044459. `windowed_frames` nhân Hamming một lần để làm nhẹ sự gián đoạn ở hai mép khung. File quá ngắn có thể được đệm 0 thành một khung. Cả 140 WAV train thực tế đều đủ dài.
4. BT1 lấy độ lớn FFT từng khung rồi trung bình 7 khung. Bốn tọa độ đầu trong vector dài 512 là 0,3207; 0,2350; 0,2985; 1,1592. Với vector tín hiệu thực, bin 0 là DC, bin 256 là Nyquist 8 kHz, các bin phía sau đại diện tần số âm và có độ lớn đối xứng. Đệm khung 400 lên 512/1024/2048 làm dày lưới tần số. Khả năng tách hai thành phần gần nhau vẫn phụ thuộc độ dài và cửa sổ của khung quan sát. [Mã FFT](../../BT1/fft.py)
5. BT2 cũng dùng 7 khung ấy. Mỗi khung qua 257 bin công suất một phía → 40 dải Mel → log công suất → DCT → 13 hệ số. Trung bình 7 hàng, được vector bắt đầu bằng −254,418; 119,290; 18,380; 12,287. MFCC cơ bản lấy một mẫu mỗi âm. K-means K=2 học hai tâm mỗi âm từ **khung** train. Một WAV lúc chấm vẫn chỉ tạo **một** vector trung bình để so với 10 tâm. [Mã MFCC](../../speech_processing/mfcc.py) · [Mã K-means](../../BT2/kmeans.py)
6. `nearest_template` lấy căn của tổng bình phương chênh lệch từng chiều rồi chọn khoảng cách nhỏ nhất. Với FFT gốc, khoảng cách tới /i/ là 6,940 và tới /u/ là 10,158. File góp một đơn vị vào ô hàng /u/, cột /i/ của ma trận validation. MFCC cơ bản lại đo /u/ = 28,678, /i/ = 100,659 và chọn đúng /u/. Hai con số thuộc hai không gian khác nhau, nhãn dự đoán là thứ có thể đối chiếu giữa hai phương pháp. [Mã khoảng cách](../../speech_processing/templates.py)

## 2. Cùng WAV đó đi qua bốn thí nghiệm

Mỗi dòng bắt đầu lại từ đối chứng. Chọn theo 140 dự đoán ngoài fold. Một WAV minh họa cơ chế, còn quyết định giữ xét trên cả bốn fold. [Tất cả tọa độ khoảng cách theo lớp](trace_validation.csv) · [Số ca sửa và phát sinh](validation_decisions.csv)

| Thay đổi | Điều gì xảy ra với 08MLD/u.wav? | Vì sao quyết định như vậy? |
|---|---|---|
| RMS trước Hamming | Nhân toàn vùng giữa với 0,05/0,044459 ≈ 1,125. FFT vẫn chọn /i/ (7,706), /u/ đứng sau (8,782). Với MFCC, c0 tăng từ −254,418 lên −247,965, ba hệ số kế tiếp gần như giữ nguyên. | Toàn validation FFT sửa 28, mất 4. Nhầm /u/→/i/ giảm 12→3, chiều /i/→/u/ giữ 5→5. RMS có ích dù riêng ví dụ này vẫn sai. Với K=2 cũng đạt tiêu chí. |
| Log từng bin FFT 512 | Chia độ lớn cho tổng cửa sổ rồi lấy 20 log10 với sàn −100 dB trước khi trung bình khung. Máy đổi sang /u/ (115,27), tiếp theo /o/ (315,96). | Sửa được ví dụ này nhưng giảm tổng 97→93, fold 3 mất ròng 7 WAV. Lưu làm kết quả âm. [Đồ thị và mẫu lớp](logfft/comparison.png) |
| Chuẩn hóa hệ số MFCC | Với một mẫu mỗi âm, bốn tọa độ đầu sau biến đổi là −1,583; 1,562; 1,266; 0,646. /u/ đứng đầu (1,765), /i/ đứng thứ hai (3,422). Với K=2, hai lớp đầu đổi từ /u/, /o/ sang /u/, /i/. | Đưa những chiều có độ phân tán khác nhau về đơn vị độ lệch chuẩn làm thay đổi trọng số trong khoảng cách. Bản một mẫu đạt 126/140, cao hơn RMS 124/140. K=2 chỉ tăng 2 WAV và một fold, dưới ngưỡng giữ. |
| Nén lũy thừa | Trên từng dải Mel, lấy lũy thừa 1/15 sau sàn số, rồi DCT. Bốn hệ số đầu thành 3,576; 1,045; 0,282; 0,126. /u/ gần nhất (0,269). | Tăng 106→118 trên validation, sửa 12 và mất 0. Giữ ở phụ lục. Nguồn ý tưởng là một khối trong PNCC của Kim & Stern. Chỉ có dữ liệu đánh giá nhận dạng nguyên âm của nhóm. [Bài báo, mục II-G](https://www.cs.cmu.edu/~robust/Papers/KimStern16.pdf) |

**Tại sao RMS tác động chủ yếu đến c0 trong ví dụ?** Nhân biên độ với g làm công suất nhân g². Nếu các dải còn ở trên sàn số, log công suất tăng cùng một hằng số ở mọi dải. DCT trực chuẩn đưa phần hằng số ấy vào c0. Hiệu ứng lên một file còn phụ thuộc sàn log và việc học lại toàn bộ mẫu/tâm. 0,05 là mức đích nhóm đã dùng trong pilot. Ngưỡng −18 dB phục vụ tìm biên trước đó.

**Tại sao fit scaler khác nhau giữa hai bộ nhận dạng?** Mẫu lớp đơn được xây từ các vector trung bình/file nên dùng các vector này để ước lượng mean/std, còn K-means học trên từng khung nên fit từ các khung. Dùng cùng scaler cho năm âm, giữ tham số ấy cho người được chấm. Trừ cùng mean ở cả hai vế tự triệt tiêu khi tính hiệu. Chia từng chiều cho std đổi trọng số thành 1/std² trong khoảng cách bình phương. Nếu trừ mean của riêng từng WAV trước khi lấy trung bình, vector thu được sẽ gần 0. [Thống kê 13 hệ số, người dùng để fit và tỷ lệ đóng góp](scaled/scales_and_contributions.csv)

## 3. Vì sao giữ cách phân đoạn?

Với `04MHB/i.wav`, 48 khung dò có P95 ≈ 0,367874. Ngưỡng ≈ 0,005830, STE khung đầu ≈ 0,123705. Khung [0,25) ms đã đạt ngưỡng nên cụm được chọn bắt đầu ở 0. Hai biên là 0 và 365 ms. Các khung dùng cho nhận dạng nằm trong [121,625; 243,3125) ms. Cắt ⅓ giữa trả MFCC (10,13), lấy toàn nguyên âm trả (35,13). Cả hai ma trận đã được so từng phần tử với hàm ở commit gốc. Ở fold 3, FFT 512 đoán /i/, MFCC cơ bản đoán /u/ dù dùng cùng biên. [Hình phóng to 50 ms đầu](audit/04MHB_i.png) · [STE từng khung](audit/04MHB_i_frames.csv) · [Clip vùng giữa](audit/04MHB_i_middle.wav)

Cả 140 file train cho 5–14 khung ổn định. Bốn file sát mép đều của 04MHB. Hai file có biên đầu ở 0. Trên hình của bốn ca ấy, vùng xanh nằm trong đoạn dao động có cấu trúc. Ở 19MXK/a, gai ngắn trước tiếng nằm ngoài vùng xanh. Những mẫu nhỏ tiếng cũng có năng lượng phổ tập trung trong vùng đã chọn. Chưa có nhãn biên thủ công để đo sai số theo ms. WAV cắt giữa đã lưu để nghe đối chiếu; lần rà soát này kiểm qua tín hiệu và hình, chưa xác nhận cảm nhận nghe của người. [Bốn ca sát mép](audit/edges.png) · [Ca nhỏ tiếng, ngắn và dài](audit/quiet_short_long.png) · [Clip và bảng đối chiếu](audit/)

## 4. Giải thích các con số lúc vấn đáp

- **Vì sao K=4 rồi lại K=2?** Theo đề phải báo cả bốn K trên test. K=4 cao nhất ở bảng đó. Bốn lượt giữ riêng người nói trong train lại cho K=2 cao nhất (117 so với 116 của K=4). K=2 được khóa trước thử nghiệm RMS và scaler.
- **Vì sao thử RMS?** Tín hiệu nhỏ tiếng có phổ biên độ nhỏ hơn khi cùng dạng sóng. Nhóm /u/ nhầm sang /i/ trong validation có RMS trung vị 0,0352, nhóm /u/ đúng là 0,0797. Đây là tương quan tạo giả thuyết. Thí nghiệm thay đổi duy nhất phép chuẩn hóa và học lại mẫu để đo tác động lên dự đoán.
- **Ai quyết định các con số?** Đề ấn định ⅓ giữa, ba kích thước FFT, 13 MFCC, Euclidean và bốn K. Khung 25 ms, bước 10 ms, Hamming, tham số tách tiếng, 40 dải Mel, RMS 0,05, seed và ngưỡng giữ là quyết định triển khai của nhóm. Ý tưởng nén 1/15 có nguồn ở bài báo. [Đề](https://docs.google.com/document/d/1_8gTg2odT3VKNFKm1GCjicfSIuFhvuGn/edit) · [Cơ sở ngữ âm và đặc trưng tiếng nói](https://web.stanford.edu/~jurafsky/slp3/old_aug25/14.pdf)
- **Điểm 68/70 có nghĩa gì?** Trên đúng 70 WAV này, bộ MFCC một mẫu sau chuẩn hóa sửa 11 lỗi, phát sinh 0. Ở validation, nó sửa 28 nhưng mất 8, fold cuối giảm 2 WAV. Test và pilot đã được xem trước. Để đưa ra kết luận độc lập cần người nói mới. Tiêu chí giữ là mức tăng thực dụng, chưa có kiểm định thống kê. [Các lỗi theo từng WAV](final/paired.csv)
- **Có thể gọi cấu hình này là tối ưu?** Có thể nói cao nhất trong các cấu hình đã thử trên bộ đã nêu. Nhóm chưa quét mọi siêu tham số. Bốn thay đổi được thử độc lập, phép nén lũy thừa xuất phát từ nghiên cứu năm 2016.
- **Đọc hình K-means thế nào?** Dấu X là các tâm của mô hình đã chọn sau 10 lần khởi tạo. Phép chiếu chỉ lấy c1,c2 để mắt nhìn được. Đường SSE bên cạnh minh họa riêng một khởi tạo seed 42, tính trên cả 13 chiều. Mỗi lần cập nhật tâm lấy trung bình các khung được gán, SSE có thể giảm hoặc giữ nguyên. [Hình và trục](final/kmeans_geometry.png)

**Một ca test có đổi nhãn.** Với `32MTP/u.wav`, biên 0,830–1,165 s, ⅓ giữa khoảng 0,942–1,053 s, có 9 khung. FFT gốc chọn /i/ (10,29 so với /u/ 10,39). FFT + RMS chọn /u/ (9,08 so với /i/ 9,27), chuyển từ ô hàng u cột i sang hàng u cột u. MFCC + scaler chọn /u/ ở khoảng cách 1,47. Có thể xem vector dùng để so, đặc trưng đầu và toàn bộ khoảng cách tới từng tâm của mọi cấu hình đã chấm. [Bản truy test](final/trace_32MTP_u.json)

## 5. Nhật ký lệnh và mốc Git

Các lệnh sau chạy từ thư mục gốc với Python 3.11.9 trong môi trường dự án. Khi cần tái lập toàn bộ, dùng `python -B -m experiments.reproduce`. Lệnh tạo một thư mục tạm mới, chạy đối chứng, tính lại từng mục, rồi đối chiếu số liệu với bản lưu. Thêm `--output TEN_THU_MUC_MOI` để giữ đầu ra. Lệnh từng mục dưới đây dùng khi muốn học riêng các khối.

| Mốc | Lệnh chạy hoặc kiểm tra | Quyết định và bằng chứng |
|---|---|---|
| 1 · `9159d76` | Dời bàn giao đến cuối theo yêu cầu Khoa | Tám cấu hình gốc nằm trong [kết quả theo đề](../README.md) |
| 2 · `73eebb9` | `python -B -m experiments.run base` | [Giao thức và fold](../../experiments/protocol.json), [32 số đúng theo fold](base/fold_scores.csv), 1.120 dự đoán ngoài fold |
| 3 · `bf91908` | `python -B -m experiments.audit` | [Nhóm nhầm và cặp đúng đối chiếu](audit/error_groups.csv), clip và ảnh. Phân đoạn giữ nguyên cho bốn phép thử |
| 4 · `b1b6341` | `python -B -m experiments.run rms` | [Kết quả RMS](rms/fold_scores.csv). Tái lập pilot FFT 97→121 và MFCC 106→124 trên validation bằng hàm librosa của repo. K=2 + RMS là phép đo mới |
| 5 · `f0f5c23` | `python -B -m experiments.run logfft` | [Log phổ](logfft/fold_scores.csv), giảm 4 ca ròng |
| 6 · `a7c1baa` | `python -B -m experiments.run scaled` | [Chuẩn hóa MFCC](scaled/fold_scores.csv), chỉ chọn cho bộ một mẫu |
| 7 · `c2e2610` | `python -B -m experiments.run power` | [Nén lũy thừa](power/fold_scores.csv), giữ ở phụ lục |
| 8 · `1a5c8a2` | `python -B -m experiments.select` | [Cấu hình khóa trước test](selection.json). Khi hòa, xét số fold tăng rồi ưu tiên đã ghi trước |
| 9 · `15f422f` | `python -B -m experiments.final` rồi `python -B -m experiments.trace` | [Bảng test gốc–mới](final/scores.csv), [hai WAV validation](trace_validation.csv). FFT RMS test 62/70 cũng khớp pilot. MFCC RMS có số test 62/70 trong pilot cũ; lượt cuối chỉ chấm biến thể một mẫu thắng validation là scaler |
| 10 · bàn giao | `python -B -m experiments.reproduce` | Chạy lại độc lập đủ 560 dự đoán gốc, hai ma trận, hai tệp khóa lựa chọn và 20 bảng thực nghiệm. Python 3.11.9, NumPy 2.4.6, SciPy 1.17.1, librosa 0.11.0, scikit-learn 1.9.1, Matplotlib 3.11.2 |

Để đọc đúng phiên bản mà vẫn giữ công việc đang làm, dùng `git show f0f5c23:experiments/run.py` để xem mã tại mốc log FFT, hoặc `git diff b1b6341 f0f5c23 -- experiments/run.py` để xem riêng phần đưa log vào. Nếu chỉ muốn trình bày một phương pháp, chạy riêng mục tương ứng. Bản baseline và các kết quả thử khác vẫn truy được từ lịch sử.

**Thứ tự đọc mã.** Sau hai hàm tách tiếng và tạo khung, đọc `features` để thấy đúng chỗ RMS/log tác động. Đọc `train_model` để thấy ai được dùng khi học tâm/scaler, rồi `predict` để thấy mỗi WAV chỉ đóng một phiếu. `validation` đổi người học và người chấm sau từng fold. `select` chỉ dùng CSV validation. `test` mới đọc thư mục test và so từng WAV với đối chứng. [Mã thực nghiệm](../../experiments/run.py) · [Quy tắc chọn](../../experiments/select.py) · [Chấm cuối](../../experiments/final.py) · [Hướng dẫn tránh rò rỉ dữ liệu](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)
