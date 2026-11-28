# Thí nghiệm 4 · Hàm đánh giá viết tay so với mạng nơ-ron (báo cáo chính)

Giữ nguyên search C của N (PVS, quiescence, TT, ordering, quản lý thời gian), chỉ thay hàm đánh giá tĩnh:

- **N**: bảng điểm viết tay.
- **Mạng**: `5/8 × N + residual`. Residual là mạng 1 lớp ẩn trên 1.260 đặc trưng quân–ô, chạy bằng accumulator nguyên cập nhật khi đi/hoàn tác (định dạng XQLAB032/064, `netw.py`).

Nhãn là điểm Pikafish depth 8. Không làm bot chỉ dùng mạng mà không search.

## Thiết kế

| Ô | Độ rộng | Dữ liệu giá trị | Nguồn dữ liệu |
|---|---|---|---|
| A | 32 | 14.662 | Corpus gốc (thế yên lặng) |
| B | 64 | 14.662 | như A |
| C | 32 | 103.485 | + tự đấu và ván arena cũ (`data_expand.py expand`) |
| D | 64 | 103.485 | như C |
| E | 32 | 1.052.946 | + ~1M thế từ 4 nguồn: tự đấu theo policy, tự đấu ngẫu nhiên, ván giữa các bot, ván arena cũ (`data_expand2.py`) |

**Cố định cho mọi ô:**
- Đặc trưng quân–ô, residual trên 5/8 N, loss Huber theo cp, lọc thế yên lặng, Pikafish depth 8.
- 32 epoch, 3 seed (3160–3162).
- Chọn checkpoint theo q-regret thấp nhất trên các thế cha của validation (mọi nước con đều gán nhãn).

## Kết quả cuối (`results/final_summary.json`)

ΔElo so với N, 100 cặp khai cuộc × 2 màu:

| Ô | Depth 5 (`runs/final-depth5`) | 10 s + 0,1 s (`runs/final-clock-j6`) |
|---|---|---|
| A | +35 [−2; +72] | −3 [−38; +31] |
| B | +38 [+9; +69] | +12 [−16; +40] |
| C | +85 [+54; +117] | +81 [+49; +117] |
| D | +74 [+40; +109] | +65 [+37; +96] |
| **E** | **+131 [+98; +166]** | **+96 [+69; +127]** |

So sánh theo cặp (chênh điểm số, CI 95%):

| Cặp | Depth 5 | Đồng hồ | Ý nghĩa |
|---|---|---|---|
| C − A | +0,07 | +0,12 | Thêm dữ liệu giúp rõ |
| D − C | −0,015 | −0,02 | Tăng độ rộng 32 → 64 không giúp |
| E − D | +0,075 [0,02; 0,13] | +0,04 [−0,005; 0,09] | E hơn D |

Trận `runs/final-ladder-j6`, cùng 10 + 0,1:

| Trận | Kết quả |
|---|---|
| NE (bảng ridge tuyến tính) vs N | **−72 Elo** |
| N vs Fairy-Stockfish skill 5 | +10 [−19; +40] |
| E vs Fairy-Stockfish skill 5 | **+158** [+119; +200] |
| N hoặc E vs Fairy skill −5 | thắng gần hết (195/5/0 và 196/3/1) |

**Holdout niêm phong** (`results/final_holdout.json`): chọn nước offline trên 241 thế cha. q-regret: N 67,5; E 56,7; B 56,9; D 60,8; C 67,0 cp. E − D = −4,1 [−13,2; +4,5]. Holdout gần như không tách được các bản; ví dụ C ngang N offline nhưng hơn N +85 Elo khi đấu.

**Lưu ý:**
- Tốc độ máy trong các trận cuối khoảng 370k nps, thấp hơn nhiều so với ngày 27/11. Kết quả đồng hồ chỉ so được trong cùng một lần chạy.
- Quy tắc chọn v2 cho D/E (`--select2`: bỏ 8 epoch đầu, trung bình q-regret trên cửa sổ 5 epoch) được đặt sau khi đã xem validation.

## Quy trình

Theo thứ tự đã chạy. Tất cả có thể tiếp tục khi bị ngắt: nhãn cache trong SQLite, ván lưu từng file.

| Bước | Lệnh | Đầu ra |
|---|---|---|
| Thế cha + nhãn mọi nước con | `python -B research/distill/pairs.py select / label / export` | `results/parents.jsonl`, `teacher.sqlite`, `pairs_dataset.json` |
| Biến thể loss V0, V3, V4 | `python -B research/distill/train_rank.py --config ...` | `results/training/`, `selected/{value,quiet,rank}.bin` |
| Cổng offline | `python -B research/distill/offline_rank.py` | `results/offline_rank.json` |
| Hai bộ khai cuộc A/B | `python -B research/distill/openings.py` | `results/openings_{A,B}.json` |
| Vòng loại | `python -B research/distill/arena.py ...` | `runs/distill-*` |
| Holdout + dữ liệu C/D | `python -B research/distill/data_expand.py holdout / expand` | `results/holdout_*`, `expanded_*` |
| Train ô A–D | `python -B research/distill/train_width.py --cell A` … | `results/width/` |
| Dữ liệu + train ô E | `sh research/distill/run_cell_e.sh` | `results/expanded2_*`, `width/E` |
| Chọn lại D/E (v2) | `train_width.py --cell D --tag v2`, rồi `--select2` | `results/width_v2/`, `selected/cell{D,E}_v2.*` |
| DLL width 64 + kiểm khớp | `build_w64.py`, `verify_w64.py`, `verify_netw.py`, `verify_native.py` | `engine/native/*tree64*`, `results/verify_*.json` |
| **Đánh giá cuối** | `sh research/distill/run_final.sh` | `results/final_holdout.json`, `runs/final-*` |
| Tổng hợp | `python -B research/distill/final_summary.py` | `results/final_summary.json` |

Module dùng chung: `dcommon.py` (đường dẫn, gán nhãn Pikafish), `netw.py` (mạng độ rộng bất kỳ + quiescence Python khớp native), `native_eval.py` (chấm nước con bằng DLL).

## File lớn không có trong git

Khoảng 900 MB dữ liệu của ô E: `results/expanded2_teacher.sqlite`, `expanded2_rows.json`, `expanded2_candidates_*.jsonl` và `width_E_prepared.pt`. Tạo lại bằng `run_cell_e.sh`. Bước này cần Pikafish 2026-09-06, tải bằng `python research/eval32/download_teacher.py`. Các blob đã chọn (`results/selected/*.bin`) và toàn bộ số liệu cuối vẫn có trong git.
