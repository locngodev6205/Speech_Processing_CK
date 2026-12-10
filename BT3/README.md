# Nhận dạng nguyên âm độc lập người nói sử dụng đặc trưng MFCC và mô hình GMM-HMM

> **Phiên bản hiện hành** dùng frame 25 ms (400 mẫu), hop 10 ms (160 mẫu), overlap 60%. Mô hình được chọn trên 7 fold Train là MFCC+Delta 26 chiều, 4 state, 1 Gaussian/state. Kết quả CV 124/140 (88,57%) và Test 58/70 (82,86%). Test đã được sử dụng trước đó. Xem [đối chứng framing](experiments/framing_comparison/README.md), gồm khóa, mô hình, CSV, đồ thị và cách tái lập baseline. Các số liệu 10 ms / 2,5 ms bên dưới mô tả phiên bản lịch sử.

- **Học phần** Phân tích phổ và nhận dạng tiếng nói
- **Lớp học phần** TODO mã lớp chính thức. Tên tệp đề ghi K23KTMT.
- **Giảng viên hướng dẫn** TODO họ tên xác nhận từ lớp học.
- **Thành viên và GitHub** TODO điền danh sách chính thức, username và liên kết từng thành viên. Kho trung gian thuộc [locngodev6205](https://github.com/locngodev6205).

BT3 là thực nghiệm độc lập, đặt cạnh BT1. Các hàm dùng chung được sao chép vào `src/preprocessing.py`. Hai bài có thể đọc cùng bộ WAV. BT3 tạo kết quả và mô hình trong chính thư mục của nó.

## Chạy lại

Cài các gói trong môi trường Python riêng. Đường dẫn dữ liệu có hai thư mục `NguyenAmHuanLuyen-16k` và `NguyenAmKiemThu-16k`. Nếu chạy ngay tại workspace này, chương trình tự nhận `Dataset_vowels` bên cạnh repo.

```bash
python -m pip install -r requirements.txt
python run.py --data /duong/dan/Dataset_vowels --phase train
python run.py --data /duong/dan/Dataset_vowels --phase test
```

Pha Train khóa mô hình tại `experiments/framing_comparison/proposed_25ms_10ms/results/locked.json`. Pha Test kiểm tra khóa và băm Train trước khi đọc Test rồi xuất mô hình, kết quả và hình trong cùng thư mục cấu hình. Dùng `--profile 10ms` để tái lập baseline trong thư mục riêng. Dùng `--phase figures` để tái tạo các hình chính từ kết quả đã lưu.

Mở các [notebook](notebooks) theo thứ tự 00–07. Notebook 05 chạy CV nếu chưa có khóa. Notebook 06 chạy Test và tạo hình nếu chưa có kết quả. Các notebook đã có dữ liệu sẽ đọc sản phẩm của lần chạy tương ứng. Có thể truyền đường dẫn chung cho Jupyter qua biến `BT3_DATA`.

## Kết quả và ảnh

- [Báo cáo nghiên cứu](REPORT.md)
- [Bảng so sánh](results/summary.csv) · [Dự đoán từng WAV](results/test_predictions.csv) · [Lưới HMM](results/hmm_grid.csv)
- [Excalidraw tự chứa ảnh](BT3_Experiments.excalidraw) · [Danh mục hình](results/excalidraw_manifest.json) · [Ảnh tổng quan trong Obsidian](outputs/excalidraw_overview.png)
- [Các bảng tham số mô hình](models) lưu dạng NPZ với tên lớp, số trạng thái, số hỗn hợp, các vector trung bình và covariance của Gaussian. `D.npz` là mô hình được chọn theo CV.

Có thể tự dựng lại canvas từ PNG bằng `python scripts/generate_excalidraw.py`. PNG nhúng giữ nguyên byte và tỷ lệ. Các kết quả hiện tại dùng Test đã được đánh giá trước đó ở BT1.

## Đối chứng đầu vào Mel Filter Bank

[So sánh Magnitude và Power](outputs/08_magnitude_vs_power/README.md) dùng lại fold, seed và cấu hình HMM của C1. Chạy lại bằng `python scripts/compare_mel_input.py`. Kết quả được lưu trong thư mục đối chứng và ảnh được thêm vào mục 08 của canvas hiện có.
