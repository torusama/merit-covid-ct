# Sửa demo epoch 0 — 21/11/2026

## Kết quả

Demo trên nhánh `train/merit-unetrpp-colab`, nền `eacbfdc`, đã chạy được
checkpoint epoch 0 trên GPU thật tại lần kiểm tra ngày 21/11/2026.
Khi đó server dùng `http://localhost:8502`.
Người dùng refresh trang; nếu còn thông báo cũ, bấm **Retry prediction**.

## Nguyên nhân và thay đổi

- Checkpoint đăng ký chưa có file hoàn chỉnh: chỉ còn file tải dở khoảng 1,4 GB.
  Đã tải tiếp từ link Drive được lưu trong báo cáo trước, không train lại.
- Khôi phục `outputs/kaggle_review_20261116/epoch0_complete/MERIT/fold-00/checkpoints/last.pt`,
  2.089.373.860 byte; SHA-256 khớp registry:
  `22596971dc0f3ff7b6796756a61cf61187ded97472a9bdf6d754766165cd6934`.
- Khôi phục `history.jsonl` từ bản log đã kiểm chứng trước; hash khớp và 32 ID
  validation tương ứng registry. Đây là lịch sử cũ, không phải kết quả train mới.
- `scripts/demo_merit.py` trước đó nuốt mọi exception và cache giá trị `None`.
  Nay lỗi được hiện trên giao diện, có traceback trong log server và nút thử lại;
  hàm cache chỉ trả về dự đoán khi thành công, không giữ kết quả lỗi.
- `tools/merit_demo.py` báo rõ file checkpoint thiếu, gồm đường dẫn cần khôi phục.
- Thêm regression tests tại `tests/test_demo_errors.py` và ghi cách xử lý trong
  `docs/merit_pipeline.md`.

## Kiểm chứng

- Hai regression tests PASS: báo tên file thiếu và thử lại thành công sau lỗi
  nạp checkpoint, không cần xóa cache lỗi bằng tay. Đây là test lỗi giả lập.
- Kiểm tra thật dùng NVIDIA GeForce GTX 1650 with Max-Q Design, checkpoint đúng
  hash, CT A-0319; chỉ đưa CT vào Dataset dự đoán, không dùng GT làm input.
- Hai output đều `512×512`, hữu hạn và trong `[0,1]`:

| Lát hiển thị | Master index | Thời gian predict | Pixel dự đoán tại 0,5 | Slice Dice trên UI |
| --- | --- | --- | --- | --- |
| 27 | 26 | 13,62 giây | 5.722 | 0,790 |
| 34 | 33 | 3,65 giây | 0 | 0,000 |

- Tổng script nạp model và hai dự đoán: 28,49 giây. Peak PyTorch allocated sau
  reset trước prediction: 1.734,22 MiB; không coi đây là bộ nhớ toàn hệ thống.
- Streamlit AppTest dùng đúng hai cache prediction vừa tạo từ GPU thật:
  không exception/error, hiển thị metric và history. Lát 34 có 120 pixel GT
  nhưng model bỏ sót toàn bộ tại ngưỡng 0,5; không phải lỗi chạy model.
- Health server HTTP 200/`ok`.

Evidence local: `outputs/demo_epoch0_verification.json`,
`outputs/demo_ui_verification.json`, `outputs/demo_error_tests.xml`.
Script kiểm tra giới hạn: `outputs/verify_epoch0_demo.py` (chạy trước khi đổi tên
file tải `.part` thành checkpoint cuối; không phải entry point train).

## Phạm vi

Không thay kiến trúc, loss, preprocessing checkpoint, dữ liệu gốc hoặc trọng số;
không train hoặc đánh giá lại đủ volume/cohort. Giữ preprocessing Native của
checkpoint epoch 0; không gắn V3 vào model cũ. Những con số validation trong UI
đến từ history đã lưu. Kiểm chứng hai lát không chứng minh chất lượng mọi ca.
## Công bố mã nguồn — 01/12/2026

Người dùng yêu cầu push năm file demo lên nhánh `train/merit-unetrpp-colab`.
Các kết quả GPU/UI phía trên là bằng chứng lịch sử ngày 21/11, không phải
kết quả vừa chạy lại. Lần kiểm tra trước công bố ngày 01/12:

- Biên dịch cú pháp ba file Python demo/test: PASS.
- `pytest tests/test_demo_errors.py`: SKIP ở bước collection vì môi trường
  hiện tại chưa cài dependency tùy chọn `streamlit`; không coi là test UI PASS.
- Không khởi động server, không chạy GPU inference hoặc train lại.
- Không đưa checkpoint, dữ liệu CT hoặc cache dự đoán vào commit.

Để chạy test UI ở môi trường nhận source: cài `python -m pip install -e ".[demo,test]"`,
sau đó chạy `python -m pytest tests/test_demo_errors.py -q`.
