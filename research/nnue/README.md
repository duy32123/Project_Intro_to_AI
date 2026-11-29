# Thí nghiệm 6 · NNUE riêng để vượt E

Mục tiêu: một bot mạnh hơn E (mạng w32 + search N) khi đấu ở 10 + 0,1, đo bằng SPRT.

## Kết quả chính (2026-11-29)

**Mạng `x128b1_l50` + search null + LMR thắng E + cùng search: +83 Elo [53; 114]** (60/28/32, SPRT chấp nhận H1 sau 60 cặp, 10+0,1).

- Mạng thuần NNUE của nhóm, không dùng N làm nền: (1.260 → 128)×2 → 1, SCReLU, ghép theo bên đi, int16. Chậm hơn E khoảng 4% nps.
- Dữ liệu: 32,8M thế từ px0 (Pika Xiangqi Zero, Kaggle `pikacat/px0data`, ODbL). Nhãn = 0,5 × kết quả ván + 0,5 × q của MCTS. Loss trong không gian sigmoid, 10 epoch, lấy epoch cuối.
- 4 biến thể (bucket, λ, độ rộng 256) đều ngang hoặc hơn E trong vòng lọc 60 ván, nhưng chưa phân biệt được với nhau.
- Chỉ số offline (MSE, regret) lại không dự đoán được Elo.

Chi tiết, bảng 4 mạng và hạn chế: `PLAN.md` mục 6. Mạng và log: nhánh `ket-qua-viec3` (`research/team_jobs/results/big/`), chạy bằng `research/team_jobs/run.py big`.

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
| `dagger.py` | Học từ ván của chính bot: chơi với Fairy 20 và tự đấu, Pikafish chấm WDL ở depth 12, đóng gói thành shard cho `train_px0.py --extra` (chạy qua `research/team_jobs/run.py dagger`) |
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
