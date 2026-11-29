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
| `lmr_nopv` | 64 | Không giảm LMR ở nút PV (beta − alpha > 1) |
| `checkext` | 128 | Check extension: bên đi bị chiếu thì search sâu thêm 1 ply |
| `rfp` | 256 | Reverse futility pruning: d ≤ 6, nút không phải PV, điểm tĩnh − 120·d ≥ beta thì cắt |
| `asp` | 512 | Aspiration window ở gốc từ d ≥ 4, ±40, trượt thì nới đôi |
| `tm` | 1024 | Quản lý thời gian: giới hạn mềm 0,7 × ngân sách, cứng 2,5 × (≤ 40% đồng hồ còn lại); xử lý trong `xuci.py` |

## Kết quả

**Giữ TT** (`runs/search-*`, 100 cặp, 50k nút/nước): hầu hết các trận chưa phân biệt được với N. Lần duy nhất "tốt hơn" (N1b + mạng C, bộ khai cuộc A, 0,542) không lặp lại trên bộ B (0,505). Ở depth 5, `seq` tiết kiệm 1–2% số nút, điểm gốc giữ nguyên 100%.

**Null + LMR** (`results/quality_f*_t*.json`): chọn nước trên holdout niêm phong của distill, mạng E, cùng thời gian mỗi nước.

| Flags | 0,2 s: độ sâu / regret cp | 1 s: độ sâu / regret cp |
|---|---|---|
| 0 (N) | 5,75 / 40,1 | 6,92 / 31,3 |
| 8 (null) | 6,68 / 38,3 | 8,40 / 30,6 |
| 24 (null + LMR) | **9,13 / 29,3** | 11,30 / 30,0 |
| 40 (null + LMR nhẹ) | 8,20 / 40,2 | 10,21 / 33,4 |

**Đấu thật** (`runs/sprt-E-nullLMR-vs-base`, SPRT [0; 10], 10+0,1, 6 job, khai cuộc A + B): cờ 24 với cờ 0, cùng mạng E: 71/43/38 trên 152 ván, **+77 Elo [46; 109]**, chấp nhận H1 sau 76 cặp. Độ sâu trung bình 8,4 so với 5,5.

**Không giảm LMR ở nút PV** (`runs/sprt-E-nopv-vs-nullLMR`, nhánh `ket-qua-team-jobs`; máy Mac chip Apple, 6 job, SPRT [0; 10]): cờ 88 với cờ 24, cùng mạng E: 82/68/96, **−20 Elo [−38; −1]**, chấp nhận H0. Độ sâu 8,8 so với 10,3. Ở 10+0,1, mất khoảng 1,5 ply thiệt hơn phần chính xác thu được ở nút PV. **Giữ cờ 24.**

Search tốt nhất: **cờ 24 (null + LMR)**. Chữ ký bench khớp từng nút trên Windows x64 và macOS ARM.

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
