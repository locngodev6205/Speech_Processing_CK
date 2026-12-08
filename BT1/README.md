# BT1 · Nhận dạng nguyên âm bằng phổ FFT

Bản hiện hành dùng **ngưỡng năng lượng thích nghi của bài thực hành Time-domain** cho từng WAV. Giữ yêu cầu của đề BT1 về 1/3 giữa, số chiều FFT, trung bình hai cấp, Euclidean và đầu ra. Baseline nguyên trạng nằm tại [BT1-baseline-ste](../BT1-baseline-ste/README.md). [Đề Word, BT1 tr. 2–3](<../K23KTMT_Yêu cầu bài thi CK_Phân tích phổ và nhận dạng tiếng nói.docx>).

## Tái lập

Từ thư mục này chạy `python -m pip install -r requirements.txt`, rồi chạy `python vowel_fft.py` hoặc **Run All** trong [BT1_FFT.ipynb](BT1_FFT.ipynb). Dữ liệu mặc định là `../Dataset_vowels`. CLI hỗ trợ `--data` và `--output`. Để tạo riêng hình phân đoạn và phân phối trên Train, dùng `python threshold_evidence.py`. Để thêm hình WAV và đường dự đoán ví dụ ở Train, dùng `python presentation_evidence.py`.

Dữ liệu thực chứa 140 WAV Train (28 mã) và 70 WAV Test (14 mã), 5 nhãn mỗi mã. Đề mô tả 105 WAV, 21 người mỗi tập. Dùng cấu trúc bộ dữ liệu đi kèm, kiểm tra mã người nói và SHA-256 của phần PCM giữa hai tập. WAV ở dạng 16 kHz, mono, PCM16. [Kiểm kê theo từng WAV](outputs/dataset.csv).

## Bảng rà soát theo công đoạn

**A** là yêu cầu của đề. **B** có quy trình đã công bố hoặc triển khai. **C** điều chỉnh từ phương pháp có nguồn. **D** là lựa chọn cũ thiếu nguồn trực tiếp.

| Công đoạn | Phương pháp cũ | Phương pháp cuối cùng | Nhóm và nguồn | Lý do và bằng chứng |
|---|---|---|---|---|
| Đọc và tiền xử lý WAV | SciPy, PCM16 chia 32768 | Giữ, xác thực tần số, kênh, kiểu mẫu, lớp, mã và checksum | B · [SciPy WAV](https://docs.scipy.org/doc/scipy/reference/generated/scipy.io.wavfile.read.html) | 210 WAV hợp lệ, Train/Test không trùng mã hoặc PCM. |
| Bỏ DC | Trừ trung bình toàn WAV | Giữ | B · Lab §3 tr. 8 | Cùng 125/140 với hoặc không bỏ DC ở cả ba NFFT. Với mẫu ví dụ, DC −8,09 × 10⁻⁶ theo toàn thang. |
| Phân đoạn STE | Mean-square khung chữ nhật 25/10 ms | STE sau Hamming, khung 30 ms dịch 10 ms. Dùng nhánh năng lượng cho một nguyên âm | A cho yêu cầu phân đoạn, C cho thuật toán · Chapter 6, Lab §1–3 | Tách được 140/140 WAV Train, 10/10 vùng giữa nằm trọn trong mốc nhìn. |
| Xác định ngưỡng | −20 dB so đỉnh WAV, chọn qua lưới tự đặt | Một nửa trung bình STE tuyến tính của riêng WAV, hệ số đúng theo mã mẫu Lab | D → C · Lab §3 tr. 9 | Dùng phép đo và công thức trong Lab, không dò hệ số. Bản Lab giữ 125/140 LOSO sau khi chỉ thay phân đoạn. Biên cuối nhìn chung cắt sớm hơn. |
| Lấy 1/3 giữa | Một phần ba giữa từ biên phát hiện | Giữ công thức và quy ước biên phải loại trừ | A · Đề BT1 tr. 2–3 | `01MDA/a.wav` giữ 960 mẫu, 490–550 ms. Dịch thử −20/+20 ms cho 121/123 trên 140 WAV, so với 125 khi giữ vị trí. |
| Độ dài và độ dịch khung | 25/10 ms ở cả hai bước | 30/10 ms cho phân đoạn, 25/10 ms cho FFT | B cho 30/10 mặc định Lab, C cho 25/10 · Lab §3 tr. 8–10 | 25/10 nằm trong miền hướng dẫn. Mẫu ví dụ có 109 khung phân đoạn và bốn khung FFT. Không dò chính xác 25 ms. |
| RMS normalization | RMS của ma trận frame chồng | RMS của mẫu 1/3 giữa, mỗi mẫu tính một lần, dùng chung hệ số cho mọi khung FFT của WAV | C · [Calandruccio và cộng sự, Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC4574911/) | Bỏ RMS từ 125/140 còn 100/140. Sau chuẩn RMS, nhân gain dương ×0,5 và ×2 cho 0/140 đổi nhãn trong kiểm tra giữ lại người nói ở NFFT 512. |
| Hamming | Hamming đối xứng cho FFT | Giữ và dùng Hamming 30 ms theo Lab cho phân đoạn | B/C · Lab (1), (4), [Harris 1978 §V-F](https://doi.org/10.1109/PROC.1978.10837) | Bỏ riêng Hamming FFT cho 123/122/122 thay cho 125/125/125. Hamming giảm rò ngoài đỉnh và mở rộng búp chính. |
| FFT và thêm mẫu 0 | FFT thư viện với NFFT 512, 1024, 2048 | Giữ. Với khung 400 mẫu, thêm 112, 624, 1648 zero | A/B · Đề, Frequency-domain lab, [NumPy FFT](https://numpy.org/doc/stable/reference/generated/numpy.fft.fft.html) | Tạo lưới 31,25 / 15,625 / 7,8125 Hz. Thời lượng quan sát vẫn 25 ms. |
| Biểu diễn vector FFT | Độ lớn của toàn phổ hai phía | Giữ độ lớn và đủ NFFT phần tử | A cho kích thước, C cho quy ước độ lớn · Đề, Frequency-domain lab | Khử pha trong biểu diễn, phổ đối xứng vì mẫu thực. Đồ thị vừa cho thấy phổ đầy đủ vừa có bản phóng 0–4 kHz. |
| Hai cấp trung bình | Trung bình frame, rồi trung bình người | Giữ thứ tự | A · Đề BT1 tr. 2–3 | Một vector cho mỗi WAV, rồi 28 vector mỗi lớp để làm một centroid, tổng 5 centroid mỗi NFFT. |
| Template Matching | Euclidean và lấy nhãn gần nhất | Giữ | A · Đề BT1, CITA 2021 §2 Hình 1 | Cấu trúc gồm nhánh học mẫu và nhánh so khớp. So Euclidean trên đủ NFFT chiều. |
| LOSO | Một người nói giữ lại mỗi fold | Giữ 28 fold, mỗi fold học mẫu từ 27 mã còn lại | B · [Kim và Park (2016), ví dụ LOSOCV](https://www.sciencedirect.com/science/article/pii/S0952197616300380) | Cả năm WAV của một mã vào cùng fold. Kết quả Train 125/140 cho cả ba NFFT, ưu tiên 512 khi hòa. |
| Đánh giá và phân tích lỗi | Kết quả từng WAV, accuracy, ma trận, tổng đóng góp theo dải | Giữ, cập nhật kết quả và tệp ví dụ | A cho đầu ra, C cho các dải chẩn đoán · Đề, khai triển chính Euclidean | 60/70 cho mỗi NFFT. Dải tần là phép phân nhóm để đọc sai số, không tham gia dự đoán. |

## Vì sao thay ngưỡng

**Baseline.** Mỗi WAV quy năng lượng chữ nhật về đỉnh. −20 dB tương ứng `E/E_đỉnh = 0,01`. Lưới gốc là −15, −20, −25, −30 và −35 dB, do bản triển khai cũ thiết lập theo kinh nghiệm. Không tìm thấy tài liệu được dùng để xác định chính năm mức này, hay cơ sở lúc đầu để bỏ các mức ngoài lưới. Đợt đo sau đó bổ sung −40 đến −5 dB bước 5 trên Train. Với NFFT 512, số đúng lần lượt là 120, 121, 125, 125, 125, 123, 124, 122. Điều đó cho thấy một miền kết quả gần nhau và không xác lập một ngưỡng chuẩn từ nguồn. [Đồ thị và thống kê baseline](../BT1-baseline-ste/outputs/presentation/research/21_threshold_origin.png).

**Lab được chọn.** Bài thực hành p. 1 (1) đặt bình phương cửa sổ vào phép đo, p. 3 minh họa trung bình bình phương, và pp. 8–10 hướng dẫn khung 20–30 ms, dịch 5–10 ms với ví dụ Hamming 30/10 ms. Mã mẫu p. 9 đặt `Ethres = mean(energy)/2`. Hình 5 p. 10 minh họa dấu voiced/unvoiced/silence chồng lên waveform. Nguồn để người học hoàn thiện các nhánh và quan sát ví dụ, chưa báo cáo sai số biên định lượng. BT1 dùng nhánh năng lượng để phát hiện nguyên âm đơn, ánh xạ quyết định ở tâm khung ra một ô dài 10 ms, giữ dải liên tiếp dài nhất nếu có hơn một dải. ZCR và ba trạng thái thuộc bài thực hành gốc. [Time-domain lab, bản môn học, ngày trên PDF 12/02/2020](<../Tai lieu tham khao/Hands-on lab on Speech Processing-Time-domain processing_2021.pdf>).

**Các nguồn đã đối chiếu.**

| Phương pháp | Thuật toán, bằng chứng của nguồn và khả năng áp dụng |
|---|---|
| Chapter 6, slide Speech/Silence discrimination | Giảng viên dùng đại lượng theo khung và đề xuất ngưỡng thủ công hoặc tự động dựa trên phân phối. Slide không quy định dãy −15…−35 dB hay một công thức ngưỡng duy nhất. [Chapter 6](<../Tai lieu tham khao/Chapter6_SPEECH SIGNAL PROCESSING_NKDuy.pdf>) |
| Rabiner & Sambur, 1975 | §III tr. 306–310 lọc dải 100–4000 Hz, lấy tổng trị tuyệt đối 10 ms, dùng `ITL = min(IMN + 0,03 × (IMX − IMN), 4 × IMN)`, `ITU = 5 × ITL`, rồi mở biên bằng ZCR. Đo nền từ 100 ms đầu. §IV tr. 311–314 cho ví dụ thu băng/microphone. Thử 10 người × 10 chữ số × 10 phiên hầu như không có lỗi biên lớn theo báo cáo, trong phạm vi SNR khoảng 30 dB trở lên. Train có `04MHB/e.wav` bắt đầu khoảng 30 ms theo mốc nhìn, nên điều kiện đầu file không được bảo đảm. [Bài báo gốc](https://web.ece.ucsb.edu/Faculty/Rabiner/ece259/Reprints/078_endpoint%20detection.pdf) |
| Lamel và cộng sự, 1981 | Mở rộng cho từ rời thu qua điện thoại bằng hệ lai giữa xác định biên và đối sánh theo thời gian. Tác giả báo cáo tỷ lệ từ chối dưới 0,5% và accuracy tiệm cận biên chỉnh tay trong điều kiện của họ. Cấu trúc đó đòi hỏi cơ chế đối sánh chuỗi khác với vector FFT cố định trong BT1. [Bài báo IEEE](https://web.ece.ucsb.edu/Faculty/Rabiner/ece259/Reprints/185_endpoint%20detector.pdf) |
| Giannakopoulos, báo cáo kỹ thuật và detectVoiced | Khung rời 50 ms, energy và spectral centroid. Làm trơn histogram, tìm hai đỉnh, đặt ngưỡng gần đỉnh thứ nhất theo trọng số W, yêu cầu cả hai đặc trưng qua ngưỡng, nới 250 ms mỗi bên rồi gộp. Hình 1 là ví dụ minh họa. Mức nới 250 ms mỗi phía lớn so với vùng Lab trung vị 280 ms của Train. [Báo cáo và mã tác giả trên MATLAB Central](https://www.mathworks.com/matlabcentral/fileexchange/28826-silence-removal-in-speech-signals) |
| MathWorks detectSpeech | Biến thể của Giannakopoulos. Thay centroid bằng độ trải phổ, dùng `W = 5`, lọc median, AND hai mặt nạ. Mặc định Hann 30 ms không overlap và gộp các đoạn cách dưới khoảng 150 ms. Tài liệu minh họa lời nói liên tục và dữ liệu Speech Commands, không báo sai số biên cho nguyên âm BT1. Xem xét chất lượng nguồn và cấu trúc, không chạy MATLAB để suy diễn kết quả. [Tài liệu MathWorks, Algorithms](https://www.mathworks.com/help/audio/ref/detectspeech.html) |
| librosa effects.split 0.11.0 | Ngưỡng mặc định 60 dB dưới RMS cực đại, khung 2048 và dịch 512. Ở 16 kHz tương ứng 128/32 ms. Đối chứng NumPy theo công thức và mã nguồn mono của phiên bản này giữ nguyên WAV ở cả 140/140 file Train. Bản đối chứng này chạy ngoài pipeline nhận dạng. [Mã nguồn chính thức](https://librosa.org/doc/0.11.0/_modules/librosa/effects.html#split) |

## Một WAV đi qua cả pipeline

`01MDA/a.wav` có 17.875 mẫu. Sau khi bỏ DC, tạo 109 khung năng lượng. Nhân mỗi khung 480 mẫu với Hamming, bình phương rồi lấy trung bình để được một `E_i`. Trung bình cả 109 giá trị là 0,0006022761, nên ngưỡng **0,0003011380**. Dải liên tiếp dài nhất qua ngưỡng có chỉ số 42–59 (đếm từ 0), tâm từ 435 đến 605 ms. Gán mỗi tâm dải rộng 10 ms cho vùng **[6880, 9760)** mẫu, tức **430–610 ms**. Chia ba, giữ **[7840, 8800)**, tức **490–550 ms**.

RMS của 960 mẫu là **0,120412**. Bốn khung FFT bắt đầu tại 7840, 8000, 8160 và 8320. Mỗi khung chia cùng RMS, nhân Hamming 400 mẫu, thêm zero và lấy độ lớn FFT. Trung bình bốn phổ cho vector file. Dự đoán minh họa bằng centroid học từ 27 mã khác trong fold LOSO, ở NFFT 512, ra **/a/**. Mô hình dùng với Test huấn luyện lại centroid từ cả 28 mã. [Hình phân đoạn](outputs/presentation/02_segmentation_middle.png) · [Khung và FFT](outputs/presentation/04_framing_fft.png) · [Hai cấp trung bình](outputs/presentation/05_feature_averaging.png) · [Dự đoán minh họa](outputs/presentation/research/13_example_trace.png).

## Kiểm tra Train và đánh giá lại Test

Trên 10 mốc nhìn gần đúng, chừa 40 ms trước/sau mỗi biên để so nền với lõi. **0/894 khung nền, 195/218 khung lõi** vượt ngưỡng. Trên 140 WAV, ngưỡng mỗi WAV biểu diễn dưới dạng `10 log₁₀(T / max E)` trải từ **−19,31 đến −7,41 dB**, trung vị **−13,07 dB**. Dùng thang này để mô tả. Thuật toán so trên thang năng lượng tuyến tính, và phép đo baseline dùng khung chữ nhật khác. [Phân phối](outputs/presentation/research/11_train_distribution.png) · [Sai số biên](outputs/presentation/research/12_train_endpoints.png).

| Đo lường | Baseline −20 dB | Phiên bản Lab |
|---|---:|---:|
| WAV Train có vùng trích đặc trưng | 140/140 | 140/140 |
| IoU đoạn nguyên âm trung vị, 10 mốc | 0,908 | 0,893 |
| Sai lệch tuyệt đối trung vị, đầu / cuối | 10 / 15 ms | 0 / 30 ms |
| 1/3 giữa nằm trọn trong mốc quan sát | 10/10 | 10/10 |
| Train LOSO, mỗi NFFT | 125/140 (89,29%) | 125/140 (89,29%) |
| Cùng Test, mỗi NFFT | 62/70 (88,57%) | 60/70 (85,71%) |

Test được mở sau khi chốt thuật toán trên Train. Cùng 70 WAV đã được dùng với baseline. Hai dự đoán đổi là `36MAQ/o.wav` (/o/→/a/) và `40MHS/o.wav` (/o/→/e/), đều từ đúng sang sai. Ma trận NFFT 512 dùng cho báo cáo theo đề và quy tắc hòa. /i/→/u/ là hướng nhầm nhiều nhất, 3 file. Với `42FQT/i.wav`, Euclidean tới /i/ 251,37, tới /u/ 245,18. Dải 500–1000 Hz đóng góp +2206,55 vào `d(i)² − d(u)²`; dải dưới 500 Hz đóng góp −915,06. Đây là truy vết quyết định của hệ thống theo phổ, chưa ước lượng formant hay kiểm định nguyên nhân sinh lý. [CSV 512](outputs/predictions_512.csv) · [CSV 1024](outputs/predictions_1024.csv) · [CSV 2048](outputs/predictions_2048.csv) · [Accuracy](outputs/accuracy.csv) · [Ma trận 512](outputs/presentation/08_confusion_512.png) · [Phân tích /i/→/u/](outputs/presentation/09_error_1.png).

Các quyết định BT1 còn thiếu bằng chứng trực tiếp từ một nghiên cứu cùng bộ dữ liệu gồm chọn 25 ms riêng cho FFT, chọn đúng Hamming đối xứng 400 mẫu ở FFT, lấy dải liên tiếp dài nhất, gán ô tâm một hop, thang chia RMS cho riêng 1/3 giữa và cách nhóm bin ở hình phân tích lỗi. Chúng có căn cứ thiết kế hoặc phép thử Train nêu trên, với mức bằng chứng khác nhau. Clip rất dài, nền mạnh hoặc một nguyên âm đứt thành nhiều đoạn có thể làm thay đổi ngưỡng trung bình hay chọn sai dải. Mười mốc quan sát gần đúng, không có chấm nhiều người và chưa đại diện cho sai số biên toàn bộ 210 WAV. Trường hợp 01MDA/a.wav cắt biên cuối sớm 150 ms so với mốc nhìn, dù cả 1/3 giữa vẫn nằm trong vùng nguyên âm quan sát.

## Tài liệu thuyết trình

[Excalidraw bản nghiên cứu](<../../Excalidraw/BT1 - FFT Vowel Recognition.excalidraw.md>) · [PNG 16:9 cho Canva](outputs/presentation/slides) · [PDF 7 slide](outputs/presentation/slides/BT1_slides_16x9.pdf) · [Đồ thị PNG và SVG từ chương trình](outputs/presentation).
