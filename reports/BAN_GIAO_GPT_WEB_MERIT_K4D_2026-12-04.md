# Bàn giao GPT Web — MERIT-UNETR++ V3 Tiling128, nhánh điều tra K4D

**Ngày chốt:** 04/12/2026, giờ Việt Nam

**Mốc bắt đầu:** bản bàn giao GPT Web `BAN_GIAO_CODEX_MERIT_V3_TILING128_K1_DEN_K4C_K4D_2026-12-02.md`. Phần K1–K4C dưới đây tóm tắt trạng thái đã nhận. Phần K4D ghi công việc từ sau mốc đó.

## 1. Trạng thái để tiếp tục ngay

- Đã audit source, dữ liệu và cách đếm Dice. Đã phân tích **6 ZIP K4D chạy trên Kaggle Tesla T4**, gồm một lần inference và năm đối chứng có optimizer updates. Đã đọc ZIP, kiểm CRC, đối chiếu cấu hình và kiểm số liệu với bản đồ dự đoán hoặc log tương ứng.
- Câu hỏi của nhóm là **vì sao Dice giảm ở một số lượt K4C POS50 dù TP tăng**. Ở lượt 18, hai ca VAL cùng có TP tăng nhưng FP tăng mạnh hơn. Lượt 50 còn một đợt bùng FP rõ ở A-0014, trên mẫu TRAIN dương, với A-0247 phản ứng nhẹ hơn.
- Hai đối chứng độc lập tại lượt 18 cho thấy **độ lớn** của update khuếch đại FP, và **hướng** của update phụ thuộc first moment tích lũy của AdamW trong trạng thái được thử. Khi bỏ first moment lịch sử rồi cân độ lớn update, mức tăng FP chuyển thành giảm ròng ở cả hai ca VAL. Chưa xác định được phần nào của 17 lượt trước đã tạo hướng đó, hay hiệu ứng có lặp tại lượt 50.
- Việc tiếp theo đã chuẩn bị là notebook **K4D Step 50 Momentum Control**. Đã kiểm synthetic trên CPU. Tại ngày chốt chưa thấy ZIP kết quả Kaggle của lượt 50. **Cần kết quả thật từ lượt 50 trước khi kết luận thêm.**
- Bài thử chính dùng **16 mẫu TRAIN lấy từ 2 volume**, đánh giá theo các panel VAL cố định. Dấu vết theo từng lượt và đối chứng LR/momentum dùng **16 mẫu VAL từ 2 volume khác**, mỗi volume 8 mẫu. Cả hai con số 16 là số slab, không phải số bệnh nhân. Kết quả dưới đây chưa phải Dice trên đầy đủ 32 VAL volume hay 40 TEST volume.

## 2. Source, dữ liệu và quy ước

### 2.1 Mốc source và nơi chạy

| Mục | Giá trị |
| --- | --- |
| Repository | `torusama/merit-covid-ct` |
| Nhánh huấn luyện | `train/merit-unetrpp-colab` |
| Worktree Codex dùng cho K4D | `C:/1_HDD/paper/merit-covid-ct-train-demo` |
| HEAD local khi bàn giao | `a82864d2b6e866ea337de99630123cba50609efb` |
| Source pin của notebook Kaggle | `3ffa2a6c383ad7203c3f93da6689d2d9b931e441` |
| Cấu hình đang đối chiếu | `configs/merit_tiling128_v3_fold0.yaml` |
| Dữ liệu V3 full512 local để đối chiếu | `C:/1_HDD/paper/material/merit_v3_precomputed_nii` |
| Dataset cắt sẵn gắn trên Kaggle ở các lượt trước | `/kaggle/input/notebooks/duonghuynh007/cut-128/TILING128_V3_FOLD0_NIFTI` |
| GPU và PyTorch trong lần chạy thật | Tesla T4, `2.11.0+cu130` |
| Môi trường kiểm CPU local | Python 3.13.16, PyTorch `2.15.0+cpu` |

HEAD local hơn source pin một commit có nội dung demo và tài liệu demo. Codex đã so sánh source pipeline, config và CLI của phép thử với pin. Các notebook, báo cáo và công cụ K4D được tạo local; phần việc K4D này chưa commit hoặc push. Các lần chạy GPU do người dùng chạy trên Kaggle, Codex đọc kết quả tải về. CuDNN được log là `92700` ở môi trường đối chứng, CUDA deterministic algorithms tắt. Các notebook liên quan tắt TF32 và cuDNN benchmark. Việc đặt seed giống nhau vẫn cho phép sai khác số học giữa các lần chạy. Cảnh báo CUDA từ tiến trình ghi log absl trong ảnh chụp POS75 xuất hiện cùng lần mà PyTorch đã ghi nhận T4 và hoàn tất inference.

### 2.2 Dữ liệu và đo lường

| Nội dung | Thiết lập |
| --- | --- |
| Cohort / Fold 0 | COVID-19-20 có 199 cặp CT/mask, gồm 127 TRAIN, 32 VAL, 40 TEST. Case/group được kiểm theo manifest. Chưa có thông tin xác nhận các volume thuộc cùng hay khác bệnh nhân. |
| Preprocessing V3 | Clip CT `[-1241, 1032]` rồi áp dụng Z-score với mean `-583.0622212292245`, std `488.0394718302036`. Thống kê fit trên 127 TRAIN. Khi nhận diện được FOV, vùng padding `-2048` bị loại khỏi phép fit tương ứng, voxel vẫn nằm trong ảnh. Tiling K4D đọc bản V3 đã xử lý và không fit lại. |
| Tile | Một mặt phẳng gốc 512×512 tách 4×4 thành 16 tile 128×128, theo tọa độ voxel và không nội suy. Export có 13.705 vị trí master Z, tương ứng 219.280 tile-master, 3.184 cặp file CT/mask. Tệp dùng để xác minh export gồm `READY_ALL_199.json`, `TILE_MANIFEST.json`, `source_metadata` và `cases`. |
| Orientation / đơn vị | Tile chuẩn hóa thứ tự trục LPS. Bản full512 local đối chiếu có bốn ca LPI trong 159 TRAIN+VAL và được quy về cùng chỉ số khi audit. Ba ca A-0161, A-0585, A-0599 thiếu khai báo đơn vị trong NIfTI. Pipeline có cơ chế cho phép diễn giải mm; đây là giả định được ghi nhận. |
| Một mẫu TRAIN/VAL | Một khóa `(case_id, tile_id, master_z)`. Mỗi lần model nhận slab `[B,1,11,128,128]`, lát chính ở index 5, có 5 lát trước và 5 lát sau. K4D dùng policy `edge/unique/index`. |
| Âm / dương | Đọc mask của **lát chính trong tile**. Dương có từ 1 pixel tổn thương trở lên, âm có 0. Mẫu âm vẫn có thể có GT ở các lát lân cận. |
| Một lượt train | Một optimizer update với batch size 1. 64 lượt dùng lại 16 mẫu, bốn lần/mẫu. Mỗi mốc VAL tính sau khi model đã cập nhật xong đến lượt đó. Lượt 0 là trước cập nhật. |
| Metric K4D | Cộng TP, FP, FN trên các lát chính của panel rồi tính hard Dice `2TP/(2TP+FP+FN)` sau ngưỡng 0,5. Recall `TP/(TP+FN)`, precision `TP/(TP+FP)`, FPR `FP/số pixel GT nền`. Đây là Dice gộp từng panel, khác cách tính trung bình Dice từng ca. |
| Inference/evaluation production | Đưa xác suất các tile về đúng vị trí của volume 512×512 rồi mới áp ngưỡng và đánh giá trên volume. B3B đã có kiểm thử ghép tile bằng dữ liệu synthetic. K4D chưa chạy đánh giá production toàn VAL hay kiểm ghép V3 thật K5. TEST được xem ở mức manifest trong audit, chưa dùng để huấn luyện hoặc kiểm voxel K4D. |

Cấu hình chẩn đoán dùng MERIT-UNETR++ đầy đủ TEP/MER/PCG, `img_size=[11,128,128]`, `feature_size=16`, depth `[3,3,3,3]`, 4 heads, instance norm, 2 lớp output, query chunk 128. Notebook cố định FP32, batch 1, PCG ramp 0, seed 42, AdamW LR `3e-4`, weight decay `1e-4`, clip gradient norm 1, ngưỡng 0,5, trừ biến được chỉ định trong đối chứng. PCG ramp 0 tắt phần hiệu chỉnh logit foreground của PCG. MERIT loss vẫn dùng Dice+CE trên các lát hợp lệ với trọng số theo khoảng cách lát, và nhánh phụ presence/alignment/salience có trọng số 0,2/0,05/0,03. Presence đọc theo từng lát.

### 2.3 Các panel phải phân biệt

| Panel | Thành phần | Mục đích |
| --- | --- | --- |
| TRAIN cố định | 8 mẫu A-0003 + 8 mẫu A-0011. Tổng 8 dương + 8 âm, 23.585 GT pixels/262.144 pixel. Mẫu dương có 969–6.147 GT pixels. | Các lượt train diagnostic K4, tùy lịch số lần chọn mẫu dương và âm thay đổi. POS50 A/B mỗi mẫu xuất hiện 4 lần. |
| VAL cũ | 8 mẫu A-0014, 4+/4−, 1.404 GT pixels/131.072 pixel. Mẫu dương có 278–554 GT pixels. | K4B/K4C và đối chiếu giữa các thí nghiệm sau. |
| VAL mở rộng ban đầu | 16 mẫu từ A-0462, A-0106, A-0319, A-0643, cộng VAL cũ thành panel 24. | Spatial inference POS75, đổi lịch POS50 và fork48. |
| VAL hai ca | 8 mẫu A-0014 + 8 mẫu A-0247, mỗi ca 4+/4−. A-0247 có 1.399 GT pixels gồm 255, 280, 325, 539. Spacing XY của hai ca xấp xỉ 0,741 mm, Z lần lượt 1 mm và 5 mm. Cả 8 mẫu âm ở panel đều có GT rỗng trong 11 lát. | Trace 0–64 và đối chứng đúng một update tại lượt 18/50. Báo riêng từng ca để thấy khác biệt. |

## 3. Kết quả đã có trong bàn giao ngày 02/12

| Bước | Kiểm tra và kết quả |
| --- | --- |
| Micro-run | 32 lượt dự định, 30 optimizer updates thực, AMP bỏ qua 2. Dự đoán chuyển nhanh từ phần lớn foreground sang gần toàn nền. TRAIN Dice 0,1642 → 0,0011, VAL 0,0213 → 0. |
| K1 | Đối chiếu 24/24 mẫu đã chọn và 96/96 tile thuộc ba ca được kiểm bằng hash. |
| K2 | Kiểm cách tính metric, FP32 có 492/492 gradient tensors finite ở phép thử. AMP init scale 65.536 gặp gradient nonfinite trong một số lượt; production config dùng init scale 1.024. PCG thay đổi logits khi ramp bật. Các vấn đề Dice vẫn xuất hiện khi FP32 và ramp 0. |
| K3 | Một mẫu dương A-0003 tile 9, Z89, GT 6.147 pixels. Dice 0,20887 → 0,955485 sau 20 cập nhật. |
| K4A | Bốn nhánh một mẫu AMP × PCG đều lên trên 0,96. Nhánh AMP+PCG1 có một lượt bị skip. |
| K4B | 64 updates FP32/ramp 0, TRAIN Dice 0,14827 → 0,38999, có mốc giữa 0,5519. VAL Dice 0,01856 → 0, TP/FP/FN cuối 0/153/1.404. |
| K4C | Mỗi arm 64 updates, cùng điểm xuất phát. POS25/POS50/POS75 có 16/32/48 lượt dương. TRAIN Dice cuối 0/0,56896/0,77926. VAL Dice cuối 0/0,0441566/0. |

K4C VAL cuối: POS25 có TP=0, FP=0, FN=1.404; POS50 733/31.063/671; POS75 0/3.562/1.404. POS50 ở lượt 48 đạt 0,18642 (151/65/1.253). POS75 ở lượt 48 đạt 0,08568 (448/8.605/956); từ 48 tới 64, xác suất trung bình trên GT giảm khoảng 0,3423 → 0,00825, nền giảm khoảng 0,154 → 0,05463. Bàn giao trước đề nghị K4D phân biệt nguyên nhân từ metric, dữ liệu/đường biên, lịch mẫu và hành vi cập nhật.

## 4. Công việc K4D kể từ bàn giao

### 4.1 Audit source, dữ liệu và metric — 02/12

- Soát cách định nghĩa sample, đọc tile/slab, nhãn presence, loss, cập nhật optimizer, tính metric và ghép volume trong `slab.py`, `dataloader.py`, `loss.py`, `model.py`, `modules.py`, `adapter.py`, `tiled.py`, `training.py`, `tiled_inference.py` và `metrics.py`. Tính lại soft/hard Dice ở 48 mục từ log/K1. So khớp 24 mẫu cố định và thống kê GT vùng tile; kiểm hash 3 cặp CT/mask đối chiếu. Không phát hiện lỗi class, trục, ghép cặp hoặc công thức metric giải thích kết quả trong phạm vi đã kiểm.
- Kiểm header và đếm GT nhị phân trên bản local của 127 TRAIN + 32 VAL. So nhóm TRAIN/VAL theo manifest. TEST chỉ đối chiếu danh sách. TRAIN có 125 LPS và 2 LPI, VAL có 30 LPS và 2 LPI ở bản local full512.
- Audit đọc voxel CT ở các tile cố định và voxel mask của 159 ca. Phạm vi này chưa bao gồm checksum độc lập của toàn bộ 6.368 file tile Kaggle. Kết quả kiểm dữ liệu được dùng để giảm phạm vi nghi vấn của K4D.
- Chạy **17 kiểm thử CPU có mục tiêu** đều PASS khoảng 19 giây, có cảnh báo quyền ghi pytest cache. Audit dữ liệu/log khoảng 20,11 giây. Probe loss synthetic chạy forward/backward để xem gradient và không tạo optimizer update.
- So K4B/POS50 thấy cùng 16 mẫu, mỗi mẫu có 4 lượt, cùng init và kết quả VAL lượt 0, nhưng **61/64 vị trí khác nhau**. Đây là lý do cần làm đối chứng lịch mẫu.

| Thống kê trên tile-master | TRAIN | VAL |
| --- | ---: | ---: |
| Tổng | 140.960 | 37.152 |
| Master dương | 8.507 (6,04%) | 2.097 (5,64%) |
| Tỷ lệ pixel tổn thương | 0,4453% | 0,2698% |
| Slab có tổn thương ở ít nhất một lát | 12,00% | 12,12% |
| Master âm nhưng có GT ở ngữ cảnh | 8.413 | 2.407 |
| Median GT pixels của master dương | 603 | 418 |
| Tỷ lệ master dương có tối đa 554 GT pixels | 47,89% | 57,89% |

Trong 24 mẫu TRAIN/VAL cố định ban đầu, cả 12 mẫu master âm đều có GT rỗng cả slab. Tỷ lệ dương POS50 cao hơn phân bố đầy đủ, và kích thước tổn thương trong mẫu TRAIN cố định lớn hơn nhóm VAL cũ. Đây là điều kiện của probe nhỏ. Trong log K4C gộp ba arm, 96/96 lượt dương và 72/96 lượt âm có norm gradient trước clip lớn hơn 1. Chi tiết POS25 là 16/16 dương, 28/48 âm; POS50 là 32/32, 29/32; POS75 là 48/48, 15/16. Số trả về từ `clip_grad_norm_` là norm **trước** clip, chưa cho biết AdamW thực sự đổi trọng số bao nhiêu.

Probe loss synthetic xác nhận CE ở tile rỗng khuyến khích giảm xác suất foreground. Khi thử xác suất phủ đều từ 0,75 xuống 0,02 trên tile GT thưa, tổng loss giảm 2,60444 → 1,27960 trong khi hard Dice giảm 0,03077 → 0. Điều đó minh họa tại sao loss giảm và Dice dưới ngưỡng rời rạc có thể đi ngược chiều. Nó chưa xác định hướng update thực ở checkpoint K4C.

### 4.2 Inference không gian từ POS75 bước 64 — 02/12

Inference trên checkpoint `K4C_POS75_LAST.pt` của lượt 64, **0 optimizer updates**. A-0014 lặp chính xác TP/FP/FN đã thấy ở K4C, rồi chạy thêm 16 mẫu VAL trên bốn ca. Loop inference 8,20 giây, peak memory 213,7 MiB, tổng audit trên T4 khoảng 75,95 giây.

| Ca / panel | TP | FP | FN | Dice |
| --- | ---: | ---: | ---: | ---: |
| A-0014 cũ | 0 | 3.562 | 1.404 | 0 |
| A-0462 | 280 | 1.613 | 774 | 0,19002 |
| A-0106 | 339 | 7.076 | 1.528 | 0,07304 |
| A-0319 | 1.404 | 6.386 | 324 | 0,29502 |
| A-0643 | 207 | 7.967 | 1.234 | 0,04306 |
| Gộp bốn ca mới | 2.230 | 23.042 | 3.860 | 0,14221 |

- Panel mới có recall 36,62% và precision 8,82%. Riêng một tile A-0319 góp 1.397/2.230 TP. Bỏ cả ca đó, Dice panel mới là 0,07563. Vì vậy A-0014 Dice 0 chỉ mô tả một phần hành vi checkpoint.
- Vành 4 pixel quanh tile chiếm 1.984/16.384 pixel. FPR đo trên số pixel nền của từng vùng ở panel mới là **2,488% tại vành, 9,897% tại lòng tile**. Hướng này thấy trên cả năm ca đã kiểm; recall tương ứng xấp xỉ 36,5% và 36,6%. Trong phép thử này FP tập trung hơn ở phần trong tile, chưa có dấu hiệu tăng FPR do vành cắt.
- Tám master âm mới có tổng 12.921 FP. Bảy slab có GT lân cận. Phép chiếu hợp các mask lân cận sang tọa độ XY của master phủ 6,98% diện tích và trùng 3.044 FP (23,56%), còn 9.877 FP bên ngoài vùng chiếu. Một slab GT rỗng cả 11 lát vẫn có 1.316 FP. Ngữ cảnh theo Z gợi ý một phần dấu vết, phần lớn FP cần giải thích khác. Không suy diễn lỗi ghép toàn volume từ probe tile này.

### 4.3 Đổi thứ tự POS50 từ lượt 0 — 03/12

**Lịch A** là thứ tự POS50 gốc, 64 mục chỉ tới 16 mẫu. **Lịch B** xen âm/dương, giữ thứ tự tương đối trong từng lớp và cùng bộ mẫu lặp theo từng block 8. Có 42/64 vị trí đổi. Cùng init, seed, dữ liệu, loss, LR, threshold. A/B mỗi arm 64 updates từ lượt 0, thời gian khoảng 48,07/45,14 giây trên T4.

| Panel / lượt | A TP / FP / FN | A Dice | B TP / FP / FN | B Dice |
| --- | ---: | ---: | ---: | ---: |
| A-0014, 48 | 646 / 12.005 / 758 | 0,09192 | 0 / 4 / 1.404 | 0 |
| A-0014, 64 | 3 / 7.061 / 1.401 | 0,00071 | 0 / 2 / 1.404 | 0 |
| Bốn ca mới, 48 | 1.134 / 15.010 / 4.956 | 0,10201 | 3 / 696 / 6.087 | 0,000884 |
| Bốn ca mới, 64 | 3.110 / 36.758 / 2.980 | 0,13534 | 1 / 262 / 6.089 | 0,000315 |

B TRAIN Dice cuối khoảng 0,5244 nhưng gần như mất foreground ở VAL. Lịch B trong lần này giảm FP đi kèm mất TP rất mạnh. Cũng dùng lịch A, kết quả khác số lịch sử K4C ở cả mốc 48 và 64; chênh norm xuất hiện từ lượt 2 cỡ `6,2e-6` dù metric đầu trùng. Do chưa đo độ lặp A/A từ cùng state ở đây, kết quả này chưa cô lập được tác động của lịch.

### 4.4 Fork từ cùng checkpoint lượt 48 — 03/12

Chạy 48 updates chung theo A rồi lưu model, optimizer, RNG. Từ cùng state đó chạy A1, A2 cùng 16 mục A, và B phần lịch xen âm/dương tương ứng. B có 10/16 vị trí khác A, cùng bộ mẫu mỗi block 8. Tổng **96 updates**. Đánh giá tại 52/56/60/64. Kiểm A/A đạt các ngưỡng lệch Dice `0.001`, recall `0.01` và tỷ lệ pixel khác `0.001`. Lệch Dice tối đa `0.0000948`, pixel khác tối đa 0,01793%. Xác suất của một số pixel lệch tới 0,1132 dù hard mask tổng thể ổn định.

| Panel / lượt | Arm | TP / FP / FN | Dice |
| --- | --- | ---: | ---: |
| A-0014, 48 | Chung | 143 / 54 / 1.261 | 0,17864 |
| Bốn ca mới, 48 | Chung | 4 / 2.322 / 6.086 | 0,00095 |
| A-0014, 52 | A1 | 133 / 7.680 / 1.271 | 0,02886 |
| A-0014, 52 | B | 332 / 5.317 / 1.072 | 0,09414 |
| A-0014, 64 | A1 | 437 / 17.640 / 967 | 0,04486 |
| A-0014, 64 | A2 | 437 / 17.632 / 967 | 0,04488 |
| A-0014, 64 | B | 0 / 12.334 / 1.404 | 0 |
| Bốn ca mới, 64 | A1 | 1.884 / 39.409 / 4.206 | 0,07952 |
| Bốn ca mới, 64 | A2 | 1.884 / 39.382 / 4.206 | 0,07957 |
| Bốn ca mới, 64 | B | 2.858 / 46.799 / 3.232 | 0,10253 |

Đổi lịch có ảnh hưởng đo được trong 16 lượt cuối từ checkpoint chung, theo từng ca và thời điểm. Cả A và B đều thấp hơn Dice A-0014 ở mốc 48 khi tới 64. A-0319 chiếm 903/974 TP tăng thêm của B so với A1 trên bốn ca mới ở 64. Kết quả A/A xác nhận độ lặp cục bộ của phép đối chứng này, chưa chứng minh tái lập toàn đường chạy từ seed.

### 4.5 Trace từng lượt, hai ca VAL — 03/12

Chạy lịch A, **64 cập nhật**, đánh giá hai ca sau mọi lượt từ 0–64, khoảng 115,07 giây. Tính lại 1.040 bản đồ tile và 130 dòng theo ca từ ZIP. GT trùng chính xác với bản V3 local. Số liệu 65 mốc nằm ở phụ lục.

| Ca | 17: TP / FP / FN / Dice | 18: TP / FP / FN / Dice | ΔTP | ΔFP |
| --- | --- | --- | ---: | ---: |
| A-0014 | 337 / 24.033 / 1.067 / 0,02615 | 404 / 33.528 / 1.000 / 0,02287 | +67 | +9.495 |
| A-0247 | 182 / 11.398 / 1.217 / 0,02805 | 190 / 16.357 / 1.209 / 0,02117 | +8 | +4.959 |

Tại lượt 18, số FP mới phát sinh lần lượt là **10.949 / 5.712** và FP cũ được gỡ **1.454 / 753**. TP tăng nên FN giảm, nhưng FP làm mẫu số Dice tăng rất mạnh. Vị trí FP mới:

| Loại vị trí | A-0014 | A-0247 |
| --- | ---: | ---: |
| Cách GT tối đa 4 pixel trên master dương | 104 | 4 |
| Xa GT trên master dương | 4.904 | 3.144 |
| Trên master GT rỗng | 5.941 | 2.564 |

Nhiều pixel vừa thành FP có xác suất quanh ngưỡng, median khoảng 0,456/0,453 trước bước và 0,540/0,543 sau bước. Lượt 14–15 A-0014 tăng FP trong khi A-0247 giảm, các lượt 16–18 cả hai cùng tăng. Cùng một mẫu TRAIN âm, A-0003 tile9 Z31, xuất hiện ở 8, 18, 38 và 60. FP giảm tại 8 và 38 ở cả hai ca, còn tại 60 thay đổi −84/+1. Trạng thái trước lượt 18 do đó cần được xét cùng mẫu hiện tại.

| Mốc | A-0014 TP / FP / FN / Dice | A-0247 TP / FP / FN / Dice |
| --- | --- | --- |
| 48 | 142 / 64 / 1.262 / 0,17640 | 0 / 3.793 / 1.399 / 0 |
| 49 | 125 / 539 / 1.279 / 0,12089 | 0 / 7.067 / 1.399 / 0 |
| 50 | 220 / 8.594 / 1.184 / 0,04306 | 1 / 7.231 / 1.398 / 0,00023 |
| 64 | 7 / 21.012 / 1.397 / 0,00062 | 427 / 8.782 / 972 / 0,08051 |

Lượt 50 có A-0014 tăng **95 TP và 8.055 FP**, A-0247 chỉ tăng **1 TP và 164 FP**. Ở lượt 51 A-0014 còn 1 TP/3.560 FP, lượt 52 còn 0 TP/2.205 FP. Đây là đường chạy trace riêng. Mốc 48 và 52 của fork48 đến từ lần chạy khác. Không ghép các dòng giữa hai lần thành một đường chạy.

### 4.6 Đối chứng độ lớn update bằng LR ở lượt 18 — 03/12

Tạo state chung sau 17 updates từ lịch A. Từ checkpoint khôi phục model, AdamW và RNG, cập nhật cùng mẫu TRAIN âm A-0003 tile9 Z31. A1/A2 giữ LR `3e-4`, B dùng `1e-4` đúng một lượt. Tổng 20 updates trên T4, 51,27 giây. A1/A2 khớp hard masks, lệch xác suất tối đa `8,05e-7`. Gradient norm trước/sau clip xấp xỉ 1,847916/1 ở cả hai LR. L2 thay đổi toàn bộ trọng số từ 0,453792 → 0,151264 (xấp xỉ 1/3).

| Ca | State 17 TP/FP/FN, Dice | A LR 3e-4 TP/FP/FN, Dice | B LR 1e-4 TP/FP/FN, Dice | ΔFP A / B |
| --- | --- | --- | --- | ---: |
| A-0014 | 335/23.872/1.069, 0,02616 | 403/33.390/1.001, 0,02290 | 354/27.096/1.050, 0,02454 | +9.518 / +3.224 |
| A-0247 | 182/11.381/1.217, 0,02808 | 191/16.329/1.208, 0,02132 | 209/13.238/1.190, 0,02816 | +4.948 / +1.857 |

So với A, mức tăng FP ròng giảm khoảng 66,13% trên A-0014 và 62,47% trên A-0247, nhưng còn tăng FP ở cả hai ca. Mốc 18 cung cấp bằng chứng về độ lớn update. Chưa có thử nghiệm kéo dài với LR thấp hơn và chưa chọn LR production từ kết quả một lượt.

### 4.7 Đối chứng hướng update AdamW ở lượt 18 — 03/12

Dựng lại checkpoint 17 cho phép thử này, rồi so A1/A2 và B **trong lần chạy này**. Các số tuyệt đối có chênh nhỏ so với đối chứng LR. B đặt về 0 **first moment cũ** (`exp_avg`) của 492 tensors ngay trước đúng một lượt, giữ `exp_avg_sq`, counter, LR, weight decay, clip và mẫu hiện tại. Bộ tối ưu vẫn nhận gradient hiện tại. Sau update AdamW của B, nhân delta trọng số theo hệ số dương 2,1970 để cân L2 toàn model theo A1. Probe này đo phản ứng theo hướng cập nhật ở cùng độ lớn; update đã cân L2 là một đối chứng nghiên cứu, chưa phải khuyến nghị cấu hình AdamW để train dài.

- A1/A2 khớp hard masks, chênh xác suất tối đa `7,45e-7`. Norm gradient trước/sau clip các arm xấp xỉ 1,848547/1. SHA gradient có lệch kể cả A/A, do đó không xác nhận tensor gradient giống từng bit.
- L2 update A 0,45276490 và B 0,45275873, lệch tương đối **0,00136%**, cosine **0,4550** (góc khoảng 62,93°). T4 mất 53,80 giây cho tổng 20 updates.

| Ca | State 17 TP/FP/FN, Dice | A gốc TP/FP/FN, Dice | B bỏ first moment cũ, cân L2 TP/FP/FN, Dice | ΔTP/ΔFP A | ΔTP/ΔFP B |
| --- | --- | --- | --- | ---: | ---: |
| A-0014 | 332/23.705/1.072, 0,02610 | 402/33.357/1.002, 0,02286 | 309/22.557/1.095, 0,02546 | +70/+9.652 | −23/−1.148 |
| A-0247 | 181/11.279/1.218, 0,02815 | 187/16.252/1.212, 0,02097 | 182/10.496/1.217, 0,03014 | +6/+4.973 | +1/−783 |

FP mới phát sinh A → B là **11.081 → 643** ở A-0014 và **5.731 → 352** ở A-0247, giảm khoảng 94% cả hai. Dưới B, Dice A-0014 tốt hơn A nhưng còn giảm nhẹ so với lượt 17 vì TP cũng giảm. Ở A-0247, B cải thiện Dice so với A và lượt 17. Đối chứng này hỗ trợ nhận định rằng lịch sử gradient trong first moment góp phần vào **hướng** gây tăng FP tại đúng state đã thử. Việc LR nhỏ giảm bùng FP là kết quả riêng về **độ lớn**, với checkpoint khác.

## 5. Việc đã chuẩn bị và còn chờ — Step 50 Momentum Control

### 5.1 Mục đích

Kiểm xem bằng chứng first moment ở lượt 18 có lặp ở **một state khác và mẫu TRAIN dương** hay không. Ở trace gốc, lượt 50 dùng A-0003 tile 4 Z96, GT 969 pixels, và đợt FP chính xảy ra ở A-0014. A-0247 vẫn đo đầy đủ, không bắt buộc phản ứng giống ca còn lại.

### 5.2 Cách notebook thực hiện

Trên Kaggle, import notebook, bật **GPU T4** và **Internet**, gắn Notebook Output có **TILING128_V3_FOLD0_NIFTI**. Nếu output của fork48 còn giữ `SHARED_STEP48.pt` thì gắn thêm output đó, rồi bấm **Run All**. Nếu dừng giữa chừng, lấy dòng lỗi và `K4D_STEP50_MOMENTUM_RESULT.json` nếu file đã được tạo.

1. Gắn lại export Tiling128 V3 và kiểm manifest, source pin, 16 mẫu TRAIN, lịch A và 16 mẫu VAL. Ưu tiên tái dùng `SHARED_STEP48.pt` của fork48 khi đúng SHA, rồi chạy lượt 49 trên A-0011 tile 6 Z156 để có state chung. Đây là checkpoint thật của một lần GPU khác với ZIP trace.
2. Nếu thiếu hoặc không khớp SHA thì dựng lại lịch A từ seed 42 tới lượt 49, có đánh giá hai VAL trong lúc dựng lại. Có thể đặt `USE_SAVED_STEP48=False` để chủ động dựng lại khi checkpoint fork không tái hiện điều kiện. Chọn đường chạy ngay trong notebook, kết quả phải ghi rõ provenance.
3. Khôi phục cùng state 49 để chạy A1/A2 nguyên bản. Chỉ chạy B khi cả hai arm A tái hiện **ΔTP > 0, ΔFP > 0 và ΔDice < 0 trên A-0014**, cùng các kiểm tra A/A trong notebook. Nếu không đạt điều kiện thì lưu bằng chứng và dừng nhánh B cho lần đó.
4. Arm B cũng dùng A-0003 tile 4 Z96. Xóa first moment lịch sử, giữ cấu hình còn lại của AdamW, cân L2 update toàn model tới sai lệch tương đối tối đa `1e-4` theo A1. Lưu norm, cosine, dữ liệu từng ca/tile, TP/FP/FN, probability maps và ZIP.
5. Tối đa **4 cập nhật mới** khi dùng lại step48 (một lượt 49, một lượt mỗi arm). Tối đa **52** nếu dựng lại từ seed. Khi có trạng thái `K4D_STEP50_MOMENTUM_COMPLETE`, lấy `K4D_STEP50_MOMENTUM_*.zip` từ Kaggle Output.

Đã kiểm synthetic CPU các phần compile, khóa lịch/panel, chấp nhận/từ chối checkpoint qua SHA, resume một bước, fallback seed, A/A, giữ gradient trong synthetic, cân L2 nhánh B và đóng ZIP. Chưa có output GPU thật được chuyển lại. Đọc kết quả theo gate trước khi diễn giải nhánh B; nếu checkpoint tái dùng không tái hiện gate, đó là kết quả về **state tái dùng**. Một lần fallback đúng điều kiện có thể cung cấp đối chứng, nhưng vẫn ghi rõ provenance và sai khác so với trace.

## 6. Kết luận trong phạm vi đã kiểm

1. **Vì sao Dice giảm ở lượt 18 và 50:** TP tăng nhưng FP tăng mạnh hơn lượng TP có thêm. Ở lượt 18 điều này xuất hiện ở cả hai ca; lượt 50 tập trung chủ yếu ở A-0014. Bản đồ pixel xác nhận biến động FP, gồm nhiều điểm nằm xa GT hoặc trên master rỗng.
2. **Vì sao FP bùng ở lượt 18:** cùng checkpoint và mẫu, giảm LR làm mức bùng nhỏ hơn; can thiệp first moment làm hướng update đổi mạnh, ở độ lớn tương đương FP ròng chuyển sang giảm. Bằng chứng này khoanh vùng AdamW tại state 17/18. Một phần tác động thể hiện qua các pixel nền đi qua ngưỡng 0,5.
3. **Vai trò lịch mẫu:** fork có A/A ổn định cho thấy thay thứ tự cập nhật từ cùng state có thể đổi kết quả VAL, và ảnh hưởng thay đổi theo ca. Mẫu âm của lượt 18 xuất hiện tại ba lượt khác với dấu FP khác. Bằng chứng cho một lịch tối ưu hoặc một loại mẫu duy nhất gây vấn đề hiện chưa đủ.
4. **Preprocessing, tile và metric:** audit không phát hiện lỗi đã nêu trong phạm vi kiểm. POS75 cũng có FPR lòng tile cao hơn vành ở các ca được kiểm. Chưa có kết quả để khẳng định cả dataset hoặc toàn pipeline production loại trừ mọi lỗi; bước K5 ghép và đánh giá V3 thật chưa làm.
5. **Còn mở:** nguồn gốc chính xác của hướng tích lũy first moment, mức lặp ở lượt 50, tác động riêng của việc đổi ngưỡng clip, mức phổ quát khi đánh giá toàn volume và hiệu quả của bất kỳ thay đổi optimizer/sampler lúc train dài. Chưa quyết chỉnh production hoặc huấn luyện chính thức. Ưu tiên đọc kết quả step50 trước khi đề xuất probe tiếp theo.

## 7. Chỉ mục tài liệu và dấu vết tái lập

Các đường dẫn `reports/`, `notebooks/` và `analysis/` dưới đây tính từ worktree ở mục 2.1. File này đủ để đọc độc lập. ZIP gốc còn hữu ích nếu cần kiểm lại probability maps, checkpoint provenance hoặc số liệu ngoài bảng tóm tắt.

| Bước | Notebook | Hướng dẫn / báo cáo |
| --- | --- | --- |
| Audit | `analysis/k4d_20261202/audit_evidence.py`, `probe_loss.py` | `reports/K4D_SOURCE_AUDIT_2026-12-02.md`; `analysis/k4d_20261202/K4D_EVIDENCE.json`, `synthetic_loss.json` |
| POS75 | `notebooks/kaggle_k4d_pos75_spatial_inference.ipynb` | `reports/K4D_KAGGLE_POS75_GUIDE.md`, `reports/K4D_POS75_KAGGLE_RESULT_2026-12-02.md` |
| POS50 Order | `notebooks/kaggle_k4d_pos50_order_control.ipynb` | `reports/K4D_POS50_ORDER_GUIDE.md`, `reports/K4D_POS50_ORDER_RESULT_2026-12-03.md` |
| Fork48 | `notebooks/kaggle_k4d_pos50_fork48.ipynb` | `reports/K4D_FORK48_GUIDE.md`, `reports/K4D_FORK48_RESULT_2026-12-03.md` |
| Trace hai ca | `notebooks/kaggle_k4d_pos50_two_case_trace.ipynb` | `reports/K4D_TWO_CASE_TRACE_GUIDE.md`, `reports/K4D_TWO_CASE_TRACE_RESULT_2026-12-03.md`; hình `analysis/k4d_20261202/K4D_TWO_CASE_TRACE_2026-12-03.png` |
| LR lượt 18 | `notebooks/kaggle_k4d_step18_lr_control.ipynb` | `reports/K4D_STEP18_LR_GUIDE.md`, `reports/K4D_STEP18_LR_RESULT_2026-12-03.md` |
| Momentum lượt 18 | `notebooks/kaggle_k4d_step18_momentum_control.ipynb` | `reports/K4D_STEP18_MOMENTUM_GUIDE.md`, `reports/K4D_STEP18_MOMENTUM_RESULT_2026-12-03.md` |
| Momentum lượt 50 | `notebooks/kaggle_k4d_step50_momentum_control.ipynb` | `reports/K4D_STEP50_MOMENTUM_GUIDE.md`; CPU synthetic PASS, chờ ZIP thật |

### Kiểm trước khi giao notebook

| Notebook | Kiểm đã thực hiện trên CPU trước khi nhận kết quả GPU |
| --- | --- |
| POS75 | Compile 5 ô, so 24 khóa VAL và vùng vành GT local, kiểm đọc dữ liệu synthetic, nhận đúng loại checkpoint và từ chối sai arm/step/split/SHA. Forward một lần với lưới production và trọng số synthetic; kiểm export đủ 24 map, trong đó 23 map giả lập. |
| POS50 Order | Compile 6 ô, so 40 khóa TRAIN/VAL với GT local, kiểm reader và guard bằng NIfTI giả lập. Chạy 2 updates CPU mỗi nhánh trên MERIT compact, kiểm init, kết quả lượt 0, clip, đầu segmentation đổi trọng số, đọc lại JSON/CSV/NPZ/ZIP. |
| Fork48 | Hai cập nhật synthetic trước checkpoint và hai cập nhật mỗi nhánh. Kiểm khôi phục model, AdamW moments và RNG, A/A trùng xác suất ở smoke test, guard nhận sai khác được giả lập, ZIP đọc lại được. |
| Trace hai ca | Compile 5 ô, so 32 khóa local, chạy 2 updates MERIT compact synthetic, kiểm bộ đếm FP theo vùng và đọc lại masks, CSV, JSON, ZIP. |
| LR lượt 18 | Compile 5 ô, đối chiếu slab âm local rỗng cả 11 lát. MERIT compact synthetic kiểm checkpoint, A/A, gate và ZIP. Kiểm riêng B thấy norm gradient giống A và L2 update xấp xỉ 1/3. |
| Momentum lượt 18 | Compile, kiểm khóa lịch/panel, A/A và archive. Synthetic kiểm giữ `exp_avg_sq`/counter khi bỏ `exp_avg`, gradient SHA giống trong probe, L2 khớp và cosine khác. GPU thực có sai biệt SHA gradient như mục 4.7. |
| Momentum lượt 50 | Compile 5 ô và smoke synthetic kiểm khóa, nạp hoặc từ chối checkpoint48, chạy tiếp, A/A, cân norm update B và ZIP. Kết quả GPU thật đang chờ. |

### ZIP từ Kaggle đã nhận

Lưu trong `C:/Users/Admin/Downloads`. Cả sáu ZIP qua kiểm CRC. Checkpoint model/optimizer được lưu theo output Kaggle tương ứng khi phép thử có tạo checkpoint; các ZIP báo cáo trên máy này không chứa checkpoint đó.

| ZIP | SHA-256 | Lượt cập nhật |
| --- | --- | ---: |
| `K4D_POS75_INFERENCE_m2ebge6_.zip` | `a02b09ee7b4da2f77dd2a36800eb9f5aed1772b0a0d8a37989690f34e010cd7a` | 0 |
| `K4D_POS50_ORDER_qc8bfg35.zip` | `ec5abcb079db667a617432f6f2d3606748be5a148ec15eaa7a2b03e0f3f9fa27` | 128 |
| `K4D_FORK48_pi1gdnm3.zip` | `a11c2ffd6051fb8c3c2ef4033cd9f213139f1a9edd21ec990004d689076e11d6` | 96 |
| `K4D_TWO_CASE__0ubq668.zip` | `b4cd4edd3a251ff3ea8a427c780963ab7fab09126c5be061bed636b92cab3db5` | 64 |
| `K4D_STEP18_LR_js5yehgd.zip` | `e0deac9f29ac21667fe693561567c454cc70a249da6f50ee79befd1664db4ea5` | 20 |
| `K4D_STEP18_MOMENTUM_48boi9gd.zip` | `028a8b67000f6bd9e71aec56828a2790bdf9acf5188fe239f5e56c449da21398` | 20 |

### Fingerprint quan trọng

| Đối tượng | SHA-256 |
| --- | --- |
| Manifest nguồn | `3061ba5e1e55f0152d5a7e5a61106dc8df1815d237dc8bbf9fd4f147250dd3d2` |
| Khóa 16 TRAIN + 8 VAL cũ | `52a60c80bffc0e8448d7a5471886bc5c2a0b2d876bd071f853b4d39f740c1544` |
| Trọng số khởi tạo dùng ở K4 | `ef81ac99c2e73b5fdc194b70c67fd7e588ed218781ddccb6660d3b87552a94aa` |
| Lịch A POS50 | `fb084258f9db4a51c20faa9ff288ac0861ae7d4f13263988f74f07f5605501a7` |
| Lịch B interleave | `579e304af7a961ed216c6fc7258b173a6a3a7ac88dbc9440a41e523566b32a16` |
| Panel 24 VAL | `c5bd8a71c7223964bf9c52e7aa56211450dad1d1999b54f8ee73a7cc0f025364` |
| Panel 16 VAL hai ca | `cc47b7a762f3020f42b74b51a2bfb9e8d6498f394bb22e26caff5942048e9c48` |
| File `SHARED_STEP48.pt`, fork48 | `907060a45212301100206c683729d58003f7b9aa4adb967d8f238fdc8e8bcbce` |
| Trọng số trong `SHARED_STEP48.pt` | `b258b64e34dc4859113a8700626b9bd4efb4ea2dffd77b90dbe921eff18316b3` |

## 8. Yêu cầu tiếp nối cho GPT Web

- Tiếp tục từ K4D và tập trung vào nguyên nhân Dice giảm. Phân biệt số đo tại lượt 18/50 với kết quả K4C, và phân biệt từng lần chạy A có cùng lịch nhưng state khác.
- Nếu có ZIP mới của lượt 50, đọc provenance checkpoint và trạng thái gate, kiểm A/A, ΔTP/ΔFP/ΔFN/Dice từng ca, gradient, L2 và cosine. Chỉ diễn giải tác động first moment nếu arm B thực sự chạy và đối chứng đạt. So FP mới/gỡ khi có dữ liệu.
- Nếu chưa có ZIP, trạng thái là notebook sẵn chạy. Giữ model, loss, preprocessing, dataset, split và checkpoint cũ. Không suy từ hai ca VAL thành kết quả toàn cohort hoặc chọn thay đổi production dựa vào một lượt.
- Khi cần đề xuất bước sau, ưu tiên phép thử ngắn có giả thuyết, biến được giữ cố định, tiêu chí kết luận và giới hạn cập nhật. Mục tiêu hiện tại là truy dấu bùng FP, trước khi quyết định thay LR, sampler hay optimizer.

## Phụ lục A. Khóa mẫu và lịch cập nhật

Mã ca dưới đây bỏ tiền tố `volume-covid19-`. Chỉ mục mẫu TRAIN trong lịch là cột `i` từ 0–15. `Index dataset` là vị trí mẫu trước khi đóng băng panel. `Master Z` là chỉ số lát chính trong volume, khác index 5 trong slab đầu vào.

| i | Ca TRAIN | Tile | Master Z | GT pixels master | Index dataset |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | A-0003 | 4 | 96 | 969 | 1260 |
| 1 | A-0003 | 3 | 163 | 0 | 1036 |
| 2 | A-0003 | 9 | 149 | 3723 | 2768 |
| 3 | A-0003 | 9 | 78 | 3733 | 2697 |
| 4 | A-0003 | 9 | 31 | 0 | 2650 |
| 5 | A-0003 | 4 | 274 | 0 | 1438 |
| 6 | A-0003 | 6 | 67 | 0 | 1813 |
| 7 | A-0003 | 9 | 89 | 6147 | 2708 |
| 8 | A-0011 | 6 | 120 | 2161 | 6552 |
| 9 | A-0011 | 7 | 200 | 0 | 6928 |
| 10 | A-0011 | 6 | 105 | 1351 | 6537 |
| 11 | A-0011 | 6 | 156 | 3451 | 6588 |
| 12 | A-0011 | 15 | 56 | 0 | 9152 |
| 13 | A-0011 | 8 | 147 | 0 | 7171 |
| 14 | A-0011 | 4 | 276 | 0 | 6116 |
| 15 | A-0011 | 6 | 125 | 2050 | 6557 |

### Panel VAL hai ca dùng cho trace và đối chứng từng lượt

| Ca VAL | Tile | Master Z | GT pixels master |
| --- | ---: | ---: | ---: |
| A-0014 | 1 | 176 | 0 |
| A-0014 | 8 | 106 | 278 |
| A-0014 | 9 | 86 | 554 |
| A-0014 | 0 | 34 | 0 |
| A-0014 | 9 | 113 | 286 |
| A-0014 | 9 | 112 | 286 |
| A-0014 | 4 | 158 | 0 |
| A-0014 | 1 | 268 | 0 |
| A-0247 | 11 | 20 | 539 |
| A-0247 | 11 | 48 | 0 |
| A-0247 | 11 | 38 | 280 |
| A-0247 | 11 | 49 | 0 |
| A-0247 | 7 | 13 | 255 |
| A-0247 | 7 | 7 | 0 |
| A-0247 | 9 | 26 | 325 |
| A-0247 | 9 | 32 | 0 |

### 16 mẫu bổ sung cho panel VAL 24

Ghép 8 dòng A-0014 ở bảng trên với 16 dòng dưới để ra panel dùng cho POS75, POS50 Order và Fork48.

| Ca VAL | Tile | Master Z | GT pixels master |
| --- | ---: | ---: | ---: |
| A-0462 | 4 | 28 | 306 |
| A-0462 | 4 | 34 | 0 |
| A-0462 | 5 | 37 | 748 |
| A-0462 | 5 | 43 | 0 |
| A-0106 | 8 | 23 | 752 |
| A-0106 | 8 | 17 | 0 |
| A-0106 | 5 | 37 | 1115 |
| A-0106 | 5 | 31 | 0 |
| A-0319 | 7 | 25 | 1505 |
| A-0319 | 7 | 19 | 0 |
| A-0319 | 9 | 43 | 223 |
| A-0319 | 9 | 36 | 0 |
| A-0643 | 9 | 41 | 396 |
| A-0643 | 9 | 47 | 0 |
| A-0643 | 13 | 30 | 1045 |
| A-0643 | 13 | 24 | 0 |

### Hai lịch POS50

Mỗi dòng là một block 8 lượt theo thứ tự chạy. Giá trị trong dòng trỏ tới cột `i` của bảng TRAIN. Lịch A là lịch gốc. Lịch B xen dương/âm và giữ bộ mẫu từng block.

**A — `A_POS50_ORIGINAL`**

```text
1,9,15,6,7,8,0,4
13,14,12,10,2,3,5,11
11,4,14,13,0,2,9,7
10,1,12,8,5,3,6,15
7,6,8,0,9,4,11,5
10,13,14,3,12,15,2,1
11,0,13,14,10,5,6,8
2,1,12,4,9,3,7,15
```

**B — `B_POS50_INTERLEAVED`**

```text
15,1,7,9,8,6,0,4
10,13,2,14,3,12,11,5
11,4,0,14,2,13,7,9
10,1,8,12,3,5,15,6
7,6,8,9,0,4,11,5
10,13,3,14,15,12,2,1
11,13,0,14,10,5,8,6
2,1,3,12,7,4,15,9
```

## Phụ lục B. Toàn bộ 65 mốc của trace hai ca

Trích từ `TRAIN_STEPS.csv` và `VAL_BY_CASE_EVERY_STEP.csv` trong `K4D_TWO_CASE__0ubq668.zip`. Dòng 0 ghi metric trước khi có update. `train_positive` chỉ GT của master trong mẫu TRAIN. TP/FP/FN và Dice mỗi ca được gộp trên đúng 8 master cố định. Norm ghi trước clip và được làm tròn 6 chữ số; Dice làm tròn 8 chữ số. Không ghép phần này với số của fork48 hay hai lần đối chứng lượt 18.

```csv
step,train_i,train_positive,pre_clip_norm,A0014_TP,A0014_FP,A0014_FN,A0014_Dice,A0247_TP,A0247_FP,A0247_FN,A0247_Dice
0,,,,916,96394,488,0.01855866,792,95360,607,0.01623766
1,1,False,6.968307,731,81032,673,0.01757909,682,85769,717,0.01552647
2,9,False,6.023743,611,64773,793,0.01829670,622,73822,777,0.01640230
3,15,True,5.951028,571,52778,833,0.02085730,626,61035,773,0.01985411
4,6,False,3.746569,550,41500,854,0.02531413,640,47208,759,0.02599143
5,7,True,7.482376,713,36113,691,0.03730055,713,40451,686,0.03350328
6,8,True,3.776617,787,33793,617,0.04374166,791,35277,608,0.04222382
7,0,True,4.610515,770,30204,634,0.04756316,818,29171,581,0.05212183
8,4,False,2.603153,684,26300,720,0.04818938,815,23683,584,0.06294165
9,13,False,4.240024,604,22461,800,0.04936859,760,18739,639,0.07273423
10,14,False,4.465655,510,18907,894,0.04898900,661,14679,738,0.07897724
11,12,False,3.063232,416,15494,988,0.04805360,562,11731,837,0.08209173
12,10,True,1.65041,334,12988,1070,0.04536194,471,9728,928,0.08122090
13,2,True,3.390525,298,12578,1106,0.04173669,492,8833,907,0.09175681
14,3,True,4.300344,264,12831,1140,0.03641630,374,8052,1025,0.07613232
15,5,False,2.574118,239,13064,1165,0.03250153,299,7337,1100,0.06618705
16,11,True,2.891761,258,15926,1146,0.02933819,212,8020,1187,0.04402450
17,11,True,2.925063,337,24033,1067,0.02615038,182,11398,1217,0.02804530
18,4,False,1.847191,404,33528,1000,0.02286620,190,16357,1209,0.02117464
19,14,False,2.504631,372,32136,1032,0.02193914,130,15087,1269,0.01564757
20,13,False,2.058457,227,20176,1177,0.02081900,49,8329,1350,0.01002352
21,0,True,2.517159,11,2152,1393,0.00616765,9,992,1390,0.00750000
22,2,True,2.659967,6,2501,1398,0.00306827,16,1253,1383,0.01199400
23,9,False,1.474482,1,1532,1403,0.00068097,20,991,1379,0.01659751
24,7,True,4.28335,5,2438,1399,0.00259943,124,1647,1275,0.07823344
25,10,True,1.72793,6,3167,1398,0.00262180,225,2083,1174,0.12139196
26,1,False,1.335669,3,1783,1401,0.00188088,210,1858,1189,0.12114220
27,12,False,1.122509,0,772,1404,0.00000000,120,1434,1279,0.08127328
28,8,True,2.370854,0,589,1404,0.00000000,69,1379,1330,0.04847208
29,5,False,0.940008,0,290,1404,0.00000000,8,1262,1391,0.00599475
30,3,True,4.741012,0,14,1404,0.00000000,2,1233,1397,0.00151860
31,6,False,1.168584,0,0,1404,0.00000000,0,257,1399,0.00000000
32,15,True,3.10155,0,0,1404,0.00000000,0,151,1399,0.00000000
33,7,True,6.068569,0,314,1404,0.00000000,0,1763,1399,0.00000000
34,6,False,0.996534,0,2813,1404,0.00000000,0,6697,1399,0.00000000
35,8,True,2.482713,2,4496,1402,0.00067774,0,10254,1399,0.00000000
36,0,True,4.743396,0,1561,1404,0.00000000,0,9619,1399,0.00000000
37,9,False,1.220421,0,91,1404,0.00000000,0,2252,1399,0.00000000
38,4,False,2.299703,0,78,1404,0.00000000,0,658,1399,0.00000000
39,11,True,5.805111,0,19,1404,0.00000000,0,1098,1399,0.00000000
40,5,False,1.096808,0,34,1404,0.00000000,0,1832,1399,0.00000000
41,10,True,3.78208,0,34,1404,0.00000000,126,1653,1273,0.07929515
42,13,False,1.882439,0,8,1404,0.00000000,77,920,1322,0.06427379
43,14,False,0.971496,0,5,1404,0.00000000,20,282,1379,0.02351558
44,3,True,7.16071,1,5,1403,0.00141844,11,169,1388,0.01393287
45,12,False,1.353815,1,6,1403,0.00141743,1,7,1398,0.00142146
46,15,True,5.881707,2,8,1402,0.00282885,0,18,1399,0.00000000
47,2,True,14.325492,3,15,1401,0.00421941,1,1065,1398,0.00081136
48,1,False,1.052414,142,64,1262,0.17639752,0,3793,1399,0.00000000
49,11,True,4.818261,125,539,1279,0.12088975,0,7067,1399,0.00000000
50,0,True,2.252755,220,8594,1184,0.04306126,1,7231,1398,0.00023172
51,13,False,1.547762,1,3560,1403,0.00040282,1,4856,1398,0.00031969
52,14,False,0.925385,0,2205,1404,0.00000000,0,1743,1399,0.00000000
53,10,True,3.541995,0,3413,1404,0.00000000,0,34,1399,0.00000000
54,5,False,1.142432,0,2727,1404,0.00000000,0,0,1399,0.00000000
55,6,False,1.279209,0,2024,1404,0.00000000,0,0,1399,0.00000000
56,8,True,4.430325,0,1589,1404,0.00000000,0,0,1399,0.00000000
57,2,True,8.205435,13,2371,1391,0.00686378,0,0,1399,0.00000000
58,1,False,1.260161,1,3965,1403,0.00037244,0,0,1399,0.00000000
59,12,False,1.28099,0,5915,1404,0.00000000,0,0,1399,0.00000000
60,4,False,1.243163,0,5831,1404,0.00000000,0,1,1399,0.00000000
61,9,False,1.202142,0,4982,1404,0.00000000,2,2,1397,0.00285103
62,3,True,11.197202,3,9997,1401,0.00052613,4,511,1395,0.00417973
63,7,True,19.755966,3,15444,1401,0.00035606,5,5081,1394,0.00154202
64,15,True,4.132215,7,21012,1397,0.00062436,427,8782,972,0.08050528
```
