# Khảo sát bổ sung BT4

Chỉ thay đổi số state, số Gaussian/state và giới hạn EM. Giữ nguyên toàn bộ pipeline MFCC. Giữ speaker I và đầy đủ 1.040 WAV. Dùng cùng 5 fold của BT4. Test chính thức do giảng viên cung cấp.

| Sản phẩm | Thư mục |
|---|---|
| Chẩn đoán speaker I, ranking, toàn bộ 52 score/WAV và phân đoạn | [speaker_I_analysis](speaker_I_analysis/) |
| Lưới 24 cấu hình, khởi tạo, confusion, từng speaker và từng từ | [extended_states](extended_states/) |
| EM 45/100, lịch sử tham số, số WAV đổi dự đoán | [em_iteration_study](em_iteration_study/) |
| Tiêu chí chọn, so sánh mô hình, kết quả Mock CLI | [selection](selection/) |
| Bundle và dự đoán baseline 7×2/45 | [baseline_S7_G2_I45](baseline_S7_G2_I45/) |
| Bằng chứng cache, checksum dataset, pipeline và fold | [provenance](provenance.json) |

Từ BT4 dùng `.venv/bin/python scripts/extend_hmm.py /đường/dẫn/Dataset_BT4` để chạy lưới và refit. Thư mục dataset có `train/` và `TextLabels.docx`. Cần cache 39 chiều được tạo với protocol ban đầu. Các lượt đã có kết quả được đọc lại. Dùng `scripts/speaker_i.py DATASET 4` rồi `scripts/speaker_blocks.py DATASET 4` để tái lập chẩn đoán speaker I. Chạy `scripts/report_extension.py` và `scripts/append_extension_canvas.py` để cập nhật báo cáo và canvas.
