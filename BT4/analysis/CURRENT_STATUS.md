# Trạng thái BT4

- Đã kiểm kê Train gồm 20 speaker, 52 lớp và 1.040 WAV.
- Đã chạy 15 tổ hợp với năm fold độc lập người nói. Chốt 7 state × 2 Gaussian/state, MFCC 39 chiều.
- OOF 864/1040 (83.08%). Đã refit 52 mô hình trên toàn Train.
- Đã diễn tập CLI trên fold 1, 175/208 (84.13%). Test chính thức chờ dữ liệu.
- [Kết quả](EXPERIMENT_RESULTS.md) · [Sản phẩm](ARTIFACT_INDEX.md) · [Chạy tại buổi thi](../QUICK_TEST.md)
