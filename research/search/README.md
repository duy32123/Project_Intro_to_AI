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
| `rfp` | 256 | Reverse futility pruning: d ≤ 6, nút không phải PV, điểm tĩnh − biên·d ≥ beta thì cắt. Biên mặc định 120; đổi được mỗi tiến trình bằng `xuci.py --rfp-margin M`, hay `NAME=FLAGS@M:BLOB` trong `xmatch.py` |
| `asp` | 512 | Aspiration window ở gốc từ d ≥ 4, ±40, trượt thì nới đôi |
| `tm` | 1024 | Quản lý thời gian: giới hạn mềm 0,7 × ngân sách, cứng 2,5 × (≤ 40% đồng hồ còn lại); xử lý trong `xuci.py` |
| `checkext_pv` | 2048 | Check extension nhẹ, chỉ ở nút PV. Không mở rộng ở chân trời (d = 0); mỗi đường đi ít hơn độ sâu gốc / 2 lần. Bị bỏ qua khi bật 128 |
| `checkext_deep` | 4096 | Như 2048 nhưng ở mọi nút có d ≥ 3 (bật cả hai thì một trong hai điều kiện là đủ) |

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

**Gói search** (việc 5 và tiếp theo; mạng `x128b1_l50`, 10+0,1, 6 job, SPRT [0; 10]):

| Trận | Thắng/hòa/thua | ΔElo [95%] | SPRT | Độ sâu TB |
|---|---|---|---|---|
| `tm` 1048 với 24 | 62/43/43 | **+45** [19; 71] | H1 | 7,98 / 7,74 |
| `rfp` 280 với 24 | 149/120/131 | +16 [1; 30] | chưa kết luận | 8,60 / 7,75 |
| `checkext` 152 với 24 | 153/100/147 | +5 [−10; 21] | chưa kết luận | 7,03 / 7,68 |
| `asp` 536 với 24 | 146/112/142 | +3 [−11; 18] | chưa kết luận | 7,72 / 7,78 |
| 1304 (= 1048 + RFP) với 1048, khai cuộc A + B + C | 136/93/105 | **+32** [15; 50] | H1 | 8,23 / 7,44 |
| 1304 biên 80 với biên 120 | 83/80/99 | −21 [−40; −4] | H0 | 9,12 / 8,81 |
| 1304 biên 160 với biên 120 | 157/153/168 | −8 [−21; 5] | H0 | 8,50 / 8,67 |
| 5400 (= 1304 + 4096) với 1304 | 221/194/229 | −4 [−15; 6] | H0 | 8,23 / 8,68 |
| 3352 (= 1304 + 2048) với 1304 | 144/109/144 (198 cặp) | ±0 | bị ngắt, LLR −1,07 | |

Ở độ sâu cố định 8, so với 1304: check extension cũ (1432) tăng 45% số nút, 3352 tăng 16%, 5400 tăng 20%. Ngay cả khi chỉ cho mở rộng 1 lần trên mỗi đường đi, số nút vẫn tăng khoảng 40%: cái tốn là mở rộng gần lá, không phải chuỗi chiếu dài.

Search tốt nhất: **cờ 1304 (null + LMR + quản lý thời gian + RFP biên 120)**. Cờ 0 vẫn khớp N; cờ 24, 88, 1304, 1432 khớp từng nút với các bản build trước. Chữ ký bench khớp từng nút trên Windows x64 và macOS ARM.

## Script

| Lệnh | Việc |
|---|---|
| `python -B research/search/xtree.py build` | Build `engine/native/windows-x64-xtree.dll` (đặt `XTREE_DLL` để dùng bản khác) |
| `python -B research/search/bench.py verify / run / seq` | Kiểm `flags=0 == N`; đếm nút; replay chuỗi nước |
| `python -B research/search/n1b_history.py --flags 3` | Kiểm warm TT == cold TT |
| `python -B research/search/xmatch.py --cand N1a=1 --base N=0 --nodes 50000 --openings A --out runs/...` | Trận theo cặp giữa hai cấu hình (`xuci.py` là front-end UCI); `--openings ABC` dùng thêm bộ C |
| `python -B research/search/openings_c.py` | Tạo bộ khai cuộc C (`research/distill/results/openings_C.json`) |
| `python -B research/team_jobs/run.py flagtest --jobs 6 --cand 1304 --base 1304 --cand-margin 80` | Một SPRT giữa hai bộ cờ (và biên RFP), mạng `x128b1_l50` |
| `python -B research/search/quality.py --flags 24 --seconds 0.2` | Chất lượng chọn nước cùng thời gian |
| `sh research/search/n1b_matches.sh` | Năm trận N1b đã chạy |

Log các trận nằm trong `results/logs/`. Chú ý: `n1b_matches.sh` dùng `windows-x64-xtree-dev.dll`, còn `quality.py` với null/LMR cần bản build từ `xtree.c` hiện tại (`windows-x64-xtree-nl.dll`).
