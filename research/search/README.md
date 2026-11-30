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
| `lmp` | 8192 | Late move pruning: nút không phải PV, không bị chiếu, d ≤ 3: bỏ nước yên tĩnh thứ i ≥ 3 + d² (trừ killer và nước chiếu) |
| `futility` | 16384 | Futility pruning: cùng điều kiện, nếu điểm tĩnh + 100 + 100·d ≤ alpha thì bỏ mọi nước yên tĩnh trừ nước đầu, killer và nước chiếu |
| `qsee` | 32768 | Quiescence (không bị chiếu) bỏ nước ăn quân có SEE âm. SEE diễn lại chuỗi đổi quân trên ô đích, mỗi bên ăn lại bằng quân rẻ nhất; bàn cờ cập nhật sau mỗi lần ăn nên ngòi pháo, chân mã, mắt tượng được tính đúng |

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
| 9496 (= 1304 + LMP) với 1304, bộ sinh nước nhanh | 351/297/320 | **+11** [3; 20] | H1 (484 cặp) | 11,06 / 10,39 |
| 17688 (= 1304 + futility) với 1304, bộ sinh nước nhanh | 232/197/211 | **+11** [2; 21] | H1 (320 cặp) | 9,91 / 9,73 |
| 25880 (= LMP + futility) với 9496 | 346/311/343 | +1 [−8; 9] | không kết luận (hết 500 cặp), LLR −2,09 | 10,98 / 10,92 |
| 42264 (= 9496 + SEE trong quiescence) với 9496 | 118/99/129 | −11 [−25; 3] | H0 (173 cặp) | 10,66 / 10,48 |

Ở độ sâu cố định 8, so với 1304: check extension cũ (1432) tăng 45% số nút, 3352 tăng 16%, 5400 tăng 20%. Ngay cả khi chỉ cho mở rộng 1 lần trên mỗi đường đi, số nút vẫn tăng khoảng 40%: cái tốn là mở rộng gần lá, không phải chuỗi chiếu dài.

Search tốt nhất: **cờ 9496 (null + LMR + quản lý thời gian + RFP biên 120 + LMP)**. Futility một mình cũng +11, nhưng thêm vào LMP thì không cộng thêm (+1): hai cách cắt cùng bỏ những nước yên tĩnh cuối danh sách ở nút gần lá. Cờ 0 vẫn khớp N; cờ 24, 88, 1304, 1432 khớp từng nút với các bản build trước. Chữ ký bench khớp từng nút trên Windows x64 và macOS ARM.

## Bộ sinh nước nhanh (`engine/native/xmovegen.h`)

`xtree.c` giờ dùng `xlegal()` thay cho `legal()` của `movegen.c` (`movegen.c` và các DLL demo không đổi). `xlegal()` trả **đúng các nước đó, đúng thứ tự đó**, nên mọi search giữ nguyên từng nút. Nó nhanh hơn nhờ hai chỗ:

1. **Bỏ bước kiểm tra chiếu khi chắc chắn không cần.** Khi bên đi không bị chiếu, nước của một quân không phải tướng chỉ làm lộ tướng nếu: rời một ô trên hàng/cột của tướng (xe, ngòi pháo, lộ mặt tướng), đứng vào một ô trên hàng/cột đó (thành ngòi pháo), hoặc rời một ô chéo cạnh tướng (chân mã, mắt tượng). Các nước khác hợp lệ mà không cần kiểm tra.
2. **Quiescence chỉ sinh nước ăn quân.** Trước đó nó sinh toàn bộ nước hợp lệ rồi mới lọc. Giờ nó chỉ dò "còn nước hợp lệ nào không" (dừng ở nước đầu tiên), và ở lá (`left = 0`) thì không sinh gì thêm.

Kiểm tra:
- So trực tiếp với `legal()` trên 3,8 triệu thế từ 20.000 ván ngẫu nhiên (97 nghìn thế đang bị chiếu, 134 triệu nước): không lệch nước nào, kể cả danh sách chỉ có nước ăn quân.
- Chữ ký khớp: cờ 0 khớp `tree.dll` (`bench.py verify`); cờ 24 và 88 khớp máy gốc; cờ 24, 1304, 1432 cùng số nút ở độ sâu 8.

Tốc độ (12 thế, độ sâu 8, mạng `x128b1_l50`, 1 luồng): cờ 1304 từ **1,09M lên 2,31M nút/giây (×2,1)**; cờ 24 từ 1,20M lên 2,34M. Bench setup với mạng E: cờ 24 từ khoảng 2,2 s còn 0,61 s, cờ 88 từ khoảng 7,5 s còn 1,25 s.

**Đấu thật** (`runs/sprt-fastgen-vs-oldgen-f1304`; cùng cờ 1304, cùng mạng; bên cũ dùng DLL build trước khi đổi, qua `xmatch.py --base-dll`; 10+0,1, 6 job, khai cuộc A + B + C): 78/50/50, **+55 Elo [31; 82]**, chấp nhận H1 sau 89 cặp. Không ván nào hết giờ. Độ sâu trung bình 11,2 so với 10,2 ply; 1,96M so với 0,88M nút/giây.

## Hình học cờ tướng đo trên ván thật (`geometry_dump.py`, `geometry_stats.c`)

527.753 thế từ 6.662 ván SPRT (mọi `runs/sprt-*`), mỗi thế kèm nước đã đi:

| Đại lượng | Giá trị |
|---|---|
| Nước ứng viên (giả hợp lệ) mỗi thế | 30,1; 11,7% bất hợp lệ |
| Ứng viên vẫn cần kiểm tra chiếu với `xlegal()` | **51,4%** (bộ sinh cũ: 100%) |
| Thế bên đi đang bị chiếu | 10,3% |
| Nước hợp lệ có chiếu | 3,6% (0,95 nước mỗi thế) |
| Nước **đã đi** có chiếu | **11,3%** (gấp 3,2 lần tỷ lệ trong các nước hợp lệ) |

Dòng 2 là lý do bộ sinh nước nhanh bỏ được gần nửa số lần gọi `attacked()`: tướng bị giam trong cung và không có quân đi chéo xa, nên chỉ các nước chạm hàng/cột của tướng hoặc ô chéo cạnh tướng mới có thể làm lộ tướng. Dòng cuối là lý do LMP và futility không bao giờ bỏ nước chiếu: nước chiếu hiếm trong danh sách nhưng được đi thường gấp ba lần.

Chạy lại: `python -B research/search/geometry_dump.py`, rồi `tools/zig-0.13/ziglang/zig.exe cc -O2 -target x86_64-windows-gnu -DXMOVEGEN_STATS -I engine/native research/search/geometry_stats.c -o research/search/build/geometry_stats.exe` và chạy file exe.

## Đối chiếu engine ngoài (bot chốt, cờ 9496, 10+0,1)

| Đối thủ | W/D/L | ΔElo [95%] |
|---|---|---|
| Fairy-Stockfish 14 skill 20 (100 ván) | 46/21/33 | +45 [17; 74] |
| Pikafish độ sâu 3 / 5 / 7 / 9 (40 ván mỗi mức) | 25/9/6 · 23/9/8 · 16/13/11 · 14/8/18 | +179 · +137 · +44 · −35 |

Pikafish làm đối thủ qua `pikafish_proxy.py` (`xmatch.py --base P7=pikafish:depth:7`). Tổng hợp toàn bộ: [../TONG_HOP_KET_QUA.md](../TONG_HOP_KET_QUA.md).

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
