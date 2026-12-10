"""Render the Vietnamese report from the current, locked evaluation outputs."""
import csv
import json
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results"


def values(name):
    with (RESULT / f"{name}.csv").open(encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def load(name):
    return json.loads((RESULT / f"{name}.json").read_text())


def pct(x):
    return f"{100*x:.2f}%".replace(".", ",")


def pp(x):
    return f"{100*x:+.2f}".replace(".", ",")


def number(x):
    return f"{x:.2f}".replace(".", ",")


def main():
    m, data, locked = (load(n) for n in ("metrics", "dataset", "locked"))
    grid, changes, pitch = (values(n) for n in ("hmm_grid", "changed_predictions", "pitch_association"))
    ds, ns, nm = locked["spec"]
    report = [f"""# Từ phổ FFT đến MFCC và HMM trên dữ liệu BT3

Trên bộ Test 70 WAV đã dùng ở BT1, FFT đạt **{m['A']['correct']}/70 ({pct(m['A']['test'])})**, MFCC + Mean đạt **{m['B']['correct']}/70 ({pct(m['B']['test'])})**, và HMM được chọn bằng Train đạt **{m['D']['correct']}/70 ({pct(m['D']['test'])})**. HMM chọn {ds} chiều, {ns} trạng thái, {nm} Gaussian mỗi trạng thái. Kết quả đo trên tập WAV hiện có. [Bảng tổng hợp](results/summary.csv) · [Đồ thị](outputs/07_summary/01_accuracy_summary.png)

## 0. Audit và tái lập BT1

Nguồn kế thừa là BT1 tại Git revision ghi trong [BT1_REVISION](src/BT1_REVISION). BT3 sao chép các hàm xử lý và chạy độc lập bằng dữ liệu chung. Đề mô tả 105/105 WAV và 21 người mỗi tập. Bản đang có trong workspace chứa {data['train']['wavs']} WAV/{data['train']['speakers']} người Train và {data['test']['wavs']} WAV/{data['test']['speakers']} người Test. Mỗi người có đủ năm nguyên âm. Mã người nói và băm PCM giữa hai tập rời nhau.

Tệp đầu vào PCM16 mono 16 kHz. Trừ DC, tính năng lượng ngắn hạn trên cửa sổ Hamming 480 mẫu với bước 160 và ngưỡng T = mean(E)/2. Giữ 1/3 giữa, chuẩn hóa RMS trên đoạn giữ lại, chia khung 160 mẫu với bước 40, nhân Hamming rồi FFT. BT1 trung bình độ lớn FFT hai phía để có một vector mỗi WAV. Centroid là trung bình các WAV cùng nhãn. Tham số 10/2,5 ms và ba NFFT được giữ nguyên. Bản tái lập dùng cùng cách chọn nhãn Euclidean. [Hình audit](outputs/00_baseline_bt1) · [LOSO lịch sử tái lập](results/bt1_loso_reproduction.csv) · [Nhãn dự đoán](results/test_predictions.csv)

| NFFT / số chiều | LOSO lịch sử | CV 7 fold chung | Test | Đặc trưng (ms) | So khớp (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"""]
    hist = {int(r["nfft"]): r for r in values("bt1_loso_reproduction")}
    for n in (512,1024,2048):
        r=m[f"FFT{n}"]
        report.append(f"| {n} | {hist[n]['correct']}/{hist[n]['total']} | {pct(r['validation'])} | {r['correct']}/{r['total']} | {number(r['extract_ms'])} | {number(r['score_ms'])} |")
    report.append("""
Thời gian trích và so khớp là trung vị 7 lượt, tính trên toàn bộ 70 WAV đã đọc và phân đoạn. Thời gian phân đoạn đo riêng trong thống kê dữ liệu. Các lượt gom đặc trưng từ đầu theo từng phương pháp. Thời gian fit của lưới là tổng thời gian đo fit của 7 fold, chịu ảnh hưởng của các worker chạy song song. [Thống kê dữ liệu](results/dataset.json) · [Accuracy từng nguyên âm](results/accuracy_by_class.csv) · [Ma trận tất cả phương pháp](results/confusion.csv)

## 1. FFT → MFCC

Cả A và B dùng cùng WAV, pre-processing, 10/2,5 ms, Mean và Euclidean. MFCC dùng một phía FFT 512 để tính P = |FFT|²/512, nhân 26 tam giác Mel Slaney đã chuẩn hóa diện tích, lấy 10 log10(max(P_mel, 10⁻¹⁰)) rồi DCT-II trực chuẩn, giữ c0–c12. Sau DCT của phổ log đã gộp theo dải, vector còn thể hiện đường bao thô và ít chi tiết từng bin. Không thêm pre-emphasis, log-energy thay thế c0, đệm frame hay CMVN cho riêng B. Các lựa chọn 26 lọc, c0–c12 và thang Slaney là cấu hình cố định của thực nghiệm BT3. [Chuỗi hình MFCC](outputs/01_fft_to_mfcc) · [Tài liệu CMU, slide 16–49](<../../Tai lieu tham khao/Spectrogram-Cepstrum-and Mel-Frequency Analysis_CMU.pdf>) · [Davis và Mermelstein](https://courses.physics.illinois.edu/ece417/fa2017/davis80.pdf)

Dùng PCA riêng cho FFT và MFCC trên toàn Train để xem phân bố khi chiếu xuống hai chiều. Mọi phép phân loại và so khoảng cách dùng vector đầy đủ. Kiểm tra cao độ bằng tự tương quan chuẩn hóa trên 50 ms quanh tâm, lược bỏ ước lượng dưới ngưỡng tương quan 0,65. Với từng nguyên âm, so độ chênh F0 giữa các cặp người nói với khoảng cách hai vector. Các cặp dùng chung bản ghi, nên hệ số Spearman là mô tả thăm dò, chưa tách được ảnh hưởng riêng của F0 hay kênh thu. [PCA](outputs/01_fft_to_mfcc/11_pca_fft_mfcc.png) · [Từng cặp và thống kê](results/pitch_association.csv) · [Đồ thị F0](outputs/01_fft_to_mfcc/12_f0_pair_distances.png)
""")
    for lab in "aeiou":
        pts = [r for r in pitch if r["vowel"] == lab]
        report.append(f"- /{lab}/ có Spearman FFT {number(float(pts[0]['spearman']))}, MFCC {number(float(pts[1]['spearman']))}. Accuracy Test từ {pct(m['A']['per_class'][lab])} thành {pct(m['B']['per_class'][lab])}.")
    med = {k: median(float(r["spearman"]) for r in pitch if r["feature"]==k) for k in ("FFT","MFCC")}
    report.append(f"""
Trung vị Spearman qua năm nguyên âm là {number(med['FFT'])} đối với FFT và {number(med['MFCC'])} đối với MFCC. Hệ số từng nguyên âm cho biết mức nhạy quan sát được trong dữ liệu này. Sự khác nhau giữa các nguyên âm giới hạn việc quy kết toàn bộ thay đổi accuracy cho cao độ.

## 2–3. Giữ chuỗi và chấm log-likelihood

Từ B sang C1, chuỗi MFCC giữ nguyên, còn Mean + Euclidean được thay bằng HMM + Forward log-likelihood. Với WAV ví dụ, đảo thứ tự các khung cho đúng cùng vector trung bình đến sai số máy. Log-likelihood HMM của chuỗi gốc và chuỗi đảo được tính trực tiếp và ghi trên hình. Đối chứng này giữ nguyên tập điểm quan sát, chỉ đổi thứ tự, nên nó cho thấy dạng thông tin mà Mean không thể thể hiện trong trường hợp này. Kết quả phân loại chung B/C1 đo đồng thời đổi mô hình và cách chấm. [Chuỗi đảo và Mean](outputs/02_mean_to_hmm/03_order_counterfactual.png) · [Năm điểm của cùng WAV Test](results/example_scores.csv)

Mỗi lớp có một HMM; observation là một vector của mỗi khung. Hidden state mô tả các pha mà HMM học được, chưa có nhãn ngữ âm gán tay. π khởi đầu cố định ở state 1, ma trận A cho tự lặp hoặc chuyển sang state tiếp theo, state cuối hấp thụ, và Forward cộng xác suất các đường trạng thái kết thúc ở bất kỳ state. Gaussian emission dùng trung bình và covariance đường chéo, có thể là hỗn hợp nhiều Gaussian. Viterbi trả đường trạng thái có log-xác suất chung cao nhất. Forward cộng các đường có thể để lấy log P(O | model). Khi đặt cạnh khoảng cách Euclidean, hai trục giữ đơn vị riêng. Log-likelihood có thể âm và được so giữa năm mô hình trên cùng một chuỗi.

Baum–Welch/EM dùng thống kê kỳ vọng theo từng chuỗi. Mã truyền lengths cho từng file khi ghép để tránh chuyển trạng thái giữa hai WAV. Khởi tạo Gaussian bằng cách chia theo vị trí tương đối của khung rồi chia hỗn hợp theo trục biến thiên lớn trong mỗi pha. Prior chuyển trạng thái, trọng số và variance giúp hạn chế lớp/hỗn hợp biến mất hoặc covariance quá nhỏ. Giữ 45 vòng tối đa và dừng khi mức cải thiện không vượt 0,05. Mã ghi riêng lượt chạm trần, lượt log-likelihood giảm và lỗi số, vì cờ hội tụ mặc định của thư viện gồm các trường hợp dừng do hết vòng hoặc giảm. [Topology, emission và Viterbi](outputs/02_mean_to_hmm) · [EM từng fold](results/validation_em.json) · [CITA 2017, mục 2 và 4](<../../Tai lieu tham khao/Paper_2017_CITA_Hoa_ĐiềuKhiểnBằngGiọngNói.pdf>) · [Rabiner (1989)](https://www.ee.columbia.edu/~dpwe/e6820/papers/Rabiner89-hmm.pdf)
""")
    for a,b in (("A","B"),("B","C1"),("C1","C2"),("C2","C3"),("A","D")):
        rr=[r for r in changes if (r["model_1"],r["model_2"])==(a,b)]
        better=sum(r["change"]=="sai → đúng" for r in rr)
        worse=sum(r["change"]=="đúng → sai" for r in rr)
        report.append(f"- {a} → {b} đổi {len(rr)} nhãn Test, gồm {better} sai → đúng và {worse} đúng → sai.")
    report.append(f"""
Danh sách đầy đủ có cả các trường hợp sai → sai. [Những file đổi dự đoán](results/changed_predictions.csv) · [Lỗi B](results/errors_B.csv) · [Lỗi C1](results/errors_C1.csv)

## 4. Delta và Delta-Delta

Delta dùng hồi quy ±2 khung theo trục thời gian, lặp mẫu biên trong phạm vi của từng WAV. Delta-Delta áp dụng cùng phép tính lên Delta. C1, C2 và C3 giữ cùng 3 trạng thái và 1 Gaussian. C2 so với C1 thay đổi {pp(m['C2']['validation']-m['C1']['validation'])} điểm % CV và {pp(m['C2']['test']-m['C1']['test'])} điểm % Test. C3 so với C2 thay đổi {pp(m['C3']['validation']-m['C2']['validation'])} điểm % CV và {pp(m['C3']['test']-m['C2']['test'])} điểm % Test. Đây là tác động quan sát với cửa sổ ngắn và vùng ổn định, nơi nhiều khung dùng chung mẫu. [Heatmap 13/26/39 chiều và ma trận](outputs/04_delta_delta_delta)

## 5. Lưới chỉ trên Train

Chia 28 người thành 7 fold, mỗi fold validation có 4 người và 20 WAV. Cùng một ánh xạ dùng cho A, B và toàn lưới. Bộ Test chỉ được mở ở tiến trình đánh giá sau khi có tệp khóa và xác minh chữ ký Train. Xếp theo trung bình accuracy; nếu hòa, ưu tiên ít tham số, nhiều lượt hội tụ hơn, rồi độ lệch chuẩn nhỏ hơn. SD mô tả độ dao động giữa các fold. Kết quả CV của D dùng cùng fold để chọn cấu hình và báo cáo điểm, nên có thể lạc quan. [Khóa cấu hình](results/locked.json) · [Ánh xạ người nói](results/folds.csv) · [27 cấu hình](results/hmm_grid.csv) · [Chẩn đoán fold](results/hmm_folds.csv)
""")
    for key,label in (("dimensions","Chiều"),("states","Trạng thái"),("mixtures","Gaussian/trạng thái")):
        series = [(v,mean(float(q["validation_mean"]) for q in grid if int(q[key])==v
                          and q["validation_mean"])) for v in sorted({int(r[key]) for r in grid})]
        report.append(f"- {label} · trung bình trên các tổ hợp còn lại: "+", ".join(f"{v} → {pct(a)}" for v,a in series)+".")
    counts={key:sum(int(r[key]) for r in grid) for key in ("converged_models","max_iter_models","decrease_models",
                                                         "warning_models","failed_fold_models")}
    tied=[r["id"] for r in grid if abs(float(r["validation_mean"])-locked["validation_mean"])<1e-10]
    report.append(f"""
Lưới có {counts['converged_models']} lượt fit hội tụ theo ngưỡng thực nghiệm, {counts['max_iter_models']} chạm giới hạn vòng, {counts['decrease_models']} có bước cuối giảm, {counts['warning_models']} cảnh báo số và {counts['failed_fold_models']} lượt mô hình thuộc các fold thất bại. Các cấu hình đồng hạng cao nhất gồm {', '.join(tied)}. Khóa **{locked['id']}** đạt {pct(locked['validation_mean'])}, SD {pct(m['D']['val_std'])}. Thay đổi số state hoặc Gaussian không bảo đảm tăng độ chính xác. [Heatmap và thứ hạng](outputs/05_hmm_hyperparameter_tuning)

## 6–7. Re-train, Test và kết luận

| Thí nghiệm | Đặc trưng | Đại diện / điểm số | CV | Test | Số tham số của 5 lớp |
| --- | --- | --- | ---: | ---: | ---: |""")
    spec_names={"A":"FFT 512","B":"MFCC 13","C1":"MFCC 13","C2":"MFCC + Δ","C3":"MFCC + Δ + ΔΔ","D":f"{ds} chiều, {ns} state, {nm} mixture"}
    for code in ("A","B","C1","C2","C3","D"):
        r=m[code]
        method="Mean / Euclidean" if code in ("A","B") else "HMM / Forward log-likelihood"
        report.append(f"| {code} | {spec_names[code]} | {method} | {pct(r['validation'])} | {pct(r['test'])} | {r['parameters']} |")
    q=m["D"]["confusion"]
    mistakes=[(q[i][j],a,b) for i,a in enumerate("aeiou") for j,b in enumerate("aeiou") if i!=j and q[i][j]]
    top=max((n for n,_,_ in mistakes),default=0)
    summary=", ".join(f"/{a}/ → /{b}/ ({n} WAV)" for n,a,b in mistakes if n==top) or "0 WAV sai"
    final_diag=load("final_diagnostics")["D"]
    hi=max(("A","B","C1","C2","C3","D"), key=lambda k:m[k]["test"])
    report.append(f"""
D được huấn luyện lại trên đủ {data['train']['wavs']} WAV Train. Nhầm lẫn nhiều nhất ở D là **{summary}**. Trạng thái EM sau re-train theo /a e i o u/ lần lượt là {', '.join(final_diag[l][0] for l in 'aeiou')}. Kết quả trên Test ở đây cao nhất là **{pct(m[hi]['test'])}**, với {', '.join(k for k in ('A','B','C1','C2','C3','D') if m[k]['test']==m[hi]['test'])}. Việc giữ cấu hình D dựa trên CV đã khóa. [Test từng file](results/test_predictions.csv) · [Ma trận D](outputs/06_final_test/01_selected_confusion.png) · [Hội tụ D](outputs/06_final_test/03_final_em.png)

Tách riêng hai mục tiêu khi dùng kết quả. Nếu tiêu chí là tái lập kết quả Test của bài trước, A là mốc kiểm chứng 512 chiều với phép so khớp đơn giản. Nếu tiêu chí là hoàn thành phép nghiên cứu BT3, D là cấu hình HMM đã chọn trên Train, dùng vector {ds} chiều và {m['D']['parameters']} tham số tự do của 5 lớp. B có biểu diễn và mẫu tham chiếu nhỏ nhất với {m['B']['parameters']} tham số, đổi lại Test thấp hơn A {abs(100*(m['B']['test']-m['A']['test'])):.2f} điểm %. Từ B sang C1 là bước tăng {pp(m['C1']['test']-m['B']['test'])} điểm % Test, còn từ C1 sang C2 là bước giảm {pp(m['C2']['test']-m['C1']['test'])} điểm %. A đạt {pct(m['A']['test'])} bằng cơ chế so khớp đơn giản, với {number(m['A']['score_ms'])} ms cho 70 WAV sau trích xuất. C1 đạt {pct(m['C1']['test'])} với {number(m['C1']['score_ms'])} ms và cần train HMM. Bảng chi phí cho phép đặt các con số này cạnh độ chính xác. [So sánh thời gian, kích thước và độ phức tạp](outputs/07_summary/04_runtime_dimensions_complexity.png)

**Giới hạn.** Tập Test đã được dùng nhiều lần ở BT1. Kích thước bộ mẫu nhỏ, chỉ một WAV mỗi lớp cho mỗi speaker, nên không tách hoàn toàn cao độ, phát âm và điều kiện thu. Với HMM, lưới giữ topology và diagonal covariance cố định. Lợi thế thứ tự ở ví dụ đảo không đảm bảo nhận dạng tốt hơn. Chưa đánh giá BT2 K-means và chưa chọn siêu tham số sau khi xem Test.

## Tài liệu và tái lập

- [Đề cuối kỳ của giảng viên](<../../K23KTMT_Yêu cầu bài thi CK_Phân tích phổ và nhận dạng tiếng nói.docx>), các mục Bài 1–3.
- [Chapter 6, tài liệu giảng viên](<../../Tai lieu tham khao/Chapter6_SPEECH SIGNAL PROCESSING_NKDuy.pdf>), phần Voiced/Unvoiced/Silence. [Lab miền thời gian](<../../Tai lieu tham khao/Hands-on lab on Speech Processing-Time-domain processing_2021.pdf>), phần energy segmentation.
- [Kishore Prahallad, CMU](<../../Tai lieu tham khao/Spectrogram-Cepstrum-and Mel-Frequency Analysis_CMU.pdf>), slide 16–49. [CITA 2021 của NKDuy và cộng sự](<../../Tai lieu tham khao/CITA_SoSanhPhuongPhapDuongBaoPhovaPhuongPhapAnhPhoTrongTimKiemAmNhac_NKDuy_2021.pdf>), phần 2–3 về đường bao và so khớp.
- [CITA 2017 của Lê Vũ Công Hòa và cộng sự](<../../Tai lieu tham khao/Paper_2017_CITA_Hoa_ĐiềuKhiểnBằngGiọngNói.pdf>), phần HMM và MFCC động. Đề đề cập mã Python trên slide học phần. Chưa tìm thấy tệp mã HMM riêng trong tài liệu và gói dữ liệu cục bộ đã kiểm tra, nên dùng lớp GMMHMM của hmmlearn.
- [README và hướng dẫn chạy](README.md) · [Excalidraw tự chứa ảnh](BT3_Experiments.excalidraw) · [Danh mục ảnh nhúng](results/excalidraw_manifest.json)
""")
    (ROOT/"REPORT.md").write_text("\n".join(report).strip()+"\n")


if __name__ == "__main__":
    main()
