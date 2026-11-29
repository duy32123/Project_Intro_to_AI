# research/ · Các thí nghiệm

Các thí nghiệm theo thứ tự thời gian. Mỗi thư mục có README riêng. Lệnh chạy từ gốc repo. Code bot dùng chung nằm trong `engine/`. Ván đấu được lưu trong `runs/`.

| # | Thư mục | Câu hỏi | Kết luận |
|---|---|---|---|
| 1 | [move_ordering](move_ordering/) | Bảng xếp nước học từ bestmove Pikafish có giúp alpha–beta duyệt ít nút hơn không? | Hạ tầng train/benchmark/UI. Repo chỉ kèm lần chạy mẫu `pilot/` |
| 2 | [eval_pilot](eval_pilot/) | Mạng residual 32 chiều có dự đoán điểm Pikafish tốt hơn bảng vị trí tuyến tính không? | Có, offline: MAE 202 cp so với 234 cp |
| 3 | [eval32](eval32/) | Đưa mạng đó (V1) vào search C của N thì có mạnh hơn không? | Không: **−92,5 Elo**. Sau quiescence, mạng xếp các nước cùng cha kém hơn N |
| 4 | [distill](distill/) | **(Báo cáo chính)** Cùng search N: hàm đánh giá viết tay so với mạng nơ-ron (residual trên 5/8 N). Độ rộng 32/64 × lượng dữ liệu | **E (w32, 1,05M thế) mạnh nhất: +131 Elo (depth 5), +96 Elo (10+0,1)**. Dữ liệu quan trọng hơn độ rộng |
| 5 | [search](search/) | Giữ TT giữa các nước, null move, LMR có giúp search N không? | Giữ TT: chưa phân biệt được. **Null + LMR: +77 Elo [46; 109]** so với search cũ (cùng mạng E, 10+0,1, SPRT chấp nhận H1). Không giảm LMR ở PV: −20 Elo, bỏ |
| 6 | [nnue](nnue/) | Vượt E bằng NNUE riêng + dữ liệu Pika Xiangqi Zero (px0)? | **Có: `x128b1_l50` + cờ 24 hơn E + cờ 24 là +83 Elo [53; 114]** (SPRT chấp nhận H1). Mạng thuần NNUE, 32,8M thế px0 |
| – | [team_jobs](team_jobs/) | Việc giao cho máy mạnh hơn: (1) SPRT cờ 88 với 24, (2) chuyển đổi px0, (3) thí nghiệm lớn: 4 mạng NNUE trên toàn bộ px0, lọc, SPRT với E + cờ 24 | Đã chạy xong. Kết quả ở nhánh `ket-qua-team-jobs` (việc 1–2) và `ket-qua-viec3` (việc 3). Hướng dẫn: `README.md`, `VIEC3_THI_NGHIEM_LON.md` |

Thư viện Python cho các thí nghiệm 3–6: `pip install -r research/requirements.txt` (NumPy, SciPy, PyTorch CPU, Zig 0.13 để build DLL trên Windows).

## Ván đấu trong `runs/` thuộc thí nghiệm nào

| Thư mục trong `runs/` | Thí nghiệm | Nội dung |
|---|---|---|
| `eval32-native-j4` | eval32 | N vs N-scale, N vs N+32 (V1); 50 cặp, 10+0,1, 4 job |
| `distill-depth5`, `distill-clock` | distill | Vòng loại V0–V4 vs N (depth 5 / đồng hồ) |
| `distill-depth5-C`, `distill-clock-C` | distill | Ô C vs N |
| `distill-depth5-ED`, `distill-clock-ED` | distill | Ô D, E (bản chọn v2) vs N |
| `final-depth5`, `final-clock-j6` | distill | **Kết quả cuối**: A–E vs N, 100 cặp, depth 5 và 10+0,1 (6 job) |
| `final-ladder-j6` | distill | **Kết quả cuối**: NE vs N; N và E (`N+32` + `cellE_v2.bin`) vs Fairy ±5 |
| `search-n1a-*`, `search-n1b-*` | search | Giữ TT (N1a/N1b) vs N ở 50k nút/nước |
| `sprt-E-nullLMR-vs-base` | search | SPRT null + LMR (cờ 24) vs search cũ, cùng mạng E, 10+0,1, 6 job |
| `sprt-E-nopv-vs-nullLMR` | team_jobs | SPRT cờ 88 (không giảm LMR ở nút PV) vs cờ 24, máy Mac: −20 Elo, H0 |
| `big-screen-*` | team_jobs (nnue) | Lọc 4 mạng px0 vs E + cờ 24, 30 cặp mỗi mạng, 10+0,1, 8 job |
| `sprt-x128b1_l50-vs-E24` | team_jobs (nnue) | **SPRT mạng px0 `x128b1_l50` vs E, cùng cờ 24: +83 Elo, H1** |

Tên các mạng trong `distill`:

| Tên | Blob trong `distill/results/selected/` | Mô tả |
|---|---|---|
| V1 | `research/eval32/selected/student32.bin` | Mạng eval32 ban đầu |
| V0 | `value.bin` | Chỉ loss giá trị (Huber cp) |
| V2 | `lambda0.25.bin` | V1 với residual nhân 0,25 |
| V3 = A | `quiet.bin` = `cellA.bin` | Loss giá trị, chỉ thế yên lặng |
| V4 | `rank.bin` | Loss giá trị + xếp hạng cặp anh em (α = 1) |
| A, B, C, D, E | `cellA.bin` … `cellE_v2.bin` | Lưới độ rộng × dữ liệu (xem `distill/README.md`) |

## Lưu ý khi đọc kết quả

- **Kết quả theo đồng hồ chỉ so được trong cùng một lần chạy.** Cùng một máy, tốc độ search thay đổi theo ngày: 1,34M nps ngày 27/11, khoảng 774k trong `eval32-native-j4`, khoảng 370k trong các trận `final-*`. Kết quả depth cố định không phụ thuộc tốc độ máy.
- Chỉ số offline (MAE, regret trên holdout) dự đoán Elo kém. Thước đo quyết định là đấu thật.
- Quy tắc chọn checkpoint v2 cho D/E (`train_width.py --select2`) được đặt **sau khi** đã xem validation. Điều này đã nêu rõ trong báo cáo.
