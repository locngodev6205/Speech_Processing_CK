# BT4 · Nhận dạng 52 từ rời rạc độc lập người nói

<!-- extended-bt4 -->

> Phiên bản bổ sung chọn **S9_G1, tối đa 45 vòng EM**, OOF **867/1.040 (83.37%)**, Mock **86.06%**. CLI mặc định nạp bundle mới. Các nhận xét ghi trước đợt bổ sung ở phần dưới mô tả baseline S7_G2 / 45. [So sánh trước/sau](experiments/selection/README.md) · [Lưới 24 cấu hình](experiments/extended_states/README.md) · [Giới hạn EM](experiments/em_iteration_study/README.md) · [Speaker I](experiments/speaker_I_analysis/ANALYSIS.md). Lệnh train của CLI refit cấu hình đã khóa. Toàn bộ nghiên cứu được tái lập bằng scripts/extend_hmm.py và scripts/speaker_i.py.

<!-- extended-bt4 -->

Mỗi từ có một GMM-HMM. Đầu vào mỗi HMM là chuỗi MFCC 39 chiều, bảo toàn thứ tự thời gian. BT4 kế thừa cách tính MFCC và khởi tạo HMM của BT3, thay vùng 1/3 giữa bằng một vùng từ liên tục giữa hai biên phát âm có đệm 100 ms mỗi đầu. Mọi tổ hợp dùng pipeline giống nhau.

## Cài đặt và chạy

```bash
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py --phase train \
  --data /duong/dan/train --labels /duong/dan/TextLabels.docx --workers 5
python run.py --phase predict --wav /duong/dan/mot-tu.wav
python run.py --phase test --data /duong/dan/test
```

Train đọc bộ A–T và nhãn chính thức. Test chỉ cần thư mục WAV và `models/final/words.npz`. CPU Linux được dùng để chạy thực nghiệm. Xem [hướng dẫn buổi thi](QUICK_TEST.md), [báo cáo](REPORT.md) và [danh mục sản phẩm](analysis/ARTIFACT_INDEX.md). Notebook đọc số liệu đã lưu. Chạy `python scripts/build_excalidraw.py` để dựng canvas từ PNG hiện có.

Tập Train lấy từ [Google Drive trong đề BT4](https://drive.google.com/drive/folders/1cI1Osib9oFyVJT878WEDKrw-AWsg-YIc?usp=sharing). WAV và TextLabels gốc nằm ngoài Git.
