# Thí nghiệm 5 · Cải tiến search: giữ TT, null move, LMR

`engine/native/xtree.c` là bản sao của search N, có thêm các cờ bật/tắt. Với `flags=0`, nó cho đúng N: `bench.py verify` cho cùng chữ ký kết quả với `tree.dll` (N) và `tree32.dll` (N + mạng). Các DLL demo không bị đổi.

| Cờ | Giá trị | Ý nghĩa |
|---|---|---|
| `keep_tt` | 1 | N1a: giữ TT giữa các nước trong một ván |
| `tt_scores` | 2 | N1b: cho phép cắt bằng điểm TT từ lần search trước |
| `tt_deeper` | 4 | N1b: entry sâu hơn yêu cầu cũng được cắt |
| `null` | 8 | Null move pruning (R = 2, hoặc 3 khi d ≥ 6) |
| `lmr` | 16 | Late move reductions, r = ⌊0,5 + ln d · ln i / 2⌋ |
| `lmr_soft` | 32 | LMR nhẹ hơn, từ nước thứ 5, chia 3 |

## Kết quả

**Giữ TT** (`runs/search-*`, 100 cặp, 50k nút/nước): hầu hết các trận chưa phân biệt được với N. Lần duy nhất "tốt hơn" (N1b + mạng C, bộ khai cuộc A, 0,542) không lặp lại trên bộ B (0,505). Ở depth 5, `seq` tiết kiệm 1–2% số nút, điểm gốc giữ nguyên 100%.

**Null + LMR** (`results/quality_f*_t*.json`): chọn nước trên holdout niêm phong của distill, mạng E, cùng thời gian mỗi nước.

| Flags | 0,2 s: độ sâu / regret cp | 1 s: độ sâu / regret cp |
|---|---|---|
| 0 (N) | 5,75 / 40,1 | 6,92 / 31,3 |
| 8 (null) | 6,68 / 38,3 | 8,40 / 30,6 |
| 24 (null + LMR) | **9,13 / 29,3** | 11,30 / 30,0 |
| 40 (null + LMR nhẹ) | 8,20 / 40,2 | 10,21 / 33,4 |

Chưa đấu ván nào với null + LMR.

**Việc còn mở:** null move và LMR hiện áp dụng cả ở nút PV (`xtree.c`, chưa kiểm tra `beta − alpha > 1`). Đây là bước A trong `research/nnue/PLAN.md`.

## Script

| Lệnh | Việc |
|---|---|
| `python -B research/search/xtree.py build` | Build `engine/native/windows-x64-xtree.dll` (đặt `XTREE_DLL` để dùng bản khác) |
| `python -B research/search/bench.py verify / run / seq` | Kiểm `flags=0 == N`; đếm nút; replay chuỗi nước |
| `python -B research/search/n1b_history.py --flags 3` | Kiểm warm TT == cold TT |
| `python -B research/search/xmatch.py --cand N1a=1 --base N=0 --nodes 50000 --openings A --out runs/...` | Trận theo cặp giữa hai cấu hình (`xuci.py` là front-end UCI) |
| `python -B research/search/quality.py --flags 24 --seconds 0.2` | Chất lượng chọn nước cùng thời gian |
| `sh research/search/n1b_matches.sh` | Năm trận N1b đã chạy |

Log các trận nằm trong `results/logs/`. Chú ý: `n1b_matches.sh` dùng `windows-x64-xtree-dev.dll`, còn `quality.py` với null/LMR cần bản build từ `xtree.c` hiện tại (`windows-x64-xtree-nl.dll`).
