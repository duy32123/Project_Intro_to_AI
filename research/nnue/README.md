# Thí nghiệm 6 · NNUE riêng để vượt E (đang làm)

Mục tiêu: một bot mạnh hơn E (mạng w32 + search N) khi đấu ở 10 + 0,1, đo bằng SPRT.

- `NOTES.md`: tổng hợp tài liệu Pikafish, nnue-pytorch, bullet, chessprogramming.
- `PLAN.md`: thứ tự các bước và điều kiện để train lớn.

| File | Việc |
|---|---|
| `encode.py` | Mã hóa 1,05M thế của ô E (distill) thành tensor `data/{train,val,val_children}.pt` |
| `train.py` | Sweep kiến trúc offline: đặc trưng `ps`/`king`, head `diff`/`stm`, lớp ẩn, bucket, factoriser. Kết quả ở `runs/<tên>/result.json` |
| `px0.py`, `policy_index.txt` | Đọc dữ liệu Pika Xiangqi Zero (Kaggle `pikacat/px0data`) và replay kiểm tra |
| `download_px0.py` | Tải `data.bin` (11,1 GB) từ Kaggle, tải tiếp được khi bị ngắt |
| `convert_px0.py` | Lọc px0 thành shard huấn luyện (`data/px0/{train,val}_NNN.pt` + `manifest.json`) |
| `train_px0.py` | Train mạng XNET (1.260 → H)×2 → 1 hoặc 8 bucket, SCReLU, loss sigmoid, trên shard px0 hoặc nhãn của ta. Xuất `runs/<tên>/net.bin`, kiểm tra lượng tử hóa và native |
| `xnet.py` | Định dạng blob XNET, lượng tử hóa, bản Python bit-exact, build và kiểm tra DLL |
| `engine/native/xnet.h` | NNUE SCReLU kiểu bullet cho native, đã nối vào `xtree.c` (evaluator 3) |

## Kết quả offline hiện có

1 seed, 1,05M thế, 24 epoch. "Best" là epoch có static regret thấp nhất, nên khá nhiễu.

| Run | Val MAE | Static regret |
|---|---|---|
| `ctrl_ps32_diff` (kiến trúc của E) | 145,7 (epoch 2) | 86,4 |
| `ps32_stm` | 119,9 | 73,5 |
| `king32_stm_fac` | 109,2 | 73,2 |
| `king128_h16` | 102,1 | **69,6** |
| `king128_h16_b9_fac` | **93,2** | 76,1 |

`data/` (tensor đã mã hóa và `px0/data.bin` nhiều GB) không có trong git. Tạo lại bằng `encode.py`, `download_px0.py` và `convert_px0.py` (hoặc `research/team_jobs/run.py`). Dữ liệu px0 theo giấy phép ODbL: ghi công, không phát hành lại.
