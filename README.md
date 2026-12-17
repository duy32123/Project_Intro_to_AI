# XiangqiLab · Bot cờ tướng: hàm đánh giá viết tay so với mạng nơ-ron

Đồ án xây dựng bot cờ tướng từ đầu: luật 10×9, search alpha–beta viết bằng C (PVS, quiescence, bảng chuyển vị), giao thức UCI, giải đấu Elo và bàn cờ chơi trên trình duyệt. Câu hỏi chính:

> Giữ nguyên search, thay hàm đánh giá viết tay (**N**) bằng một mạng nơ-ron nhỏ học từ điểm của Pikafish thì bot mạnh lên bao nhiêu?

## Kết quả chính

Mạng = `5/8 × N + residual`, với residual là mạng 1 lớp ẩn trên đặc trưng quân–ô. Mỗi bot đấu N trên 100 cặp khai cuộc × 2 màu. ΔElo kèm khoảng tin cậy 95%:

| Bot | Mạng / dữ liệu | Depth 5 | Đồng hồ 10 s + 0,1 s |
|---|---|---|---|
| A | rộng 32 / 14,7 nghìn thế | +35 [−2; +72] | −3 [−38; +31] |
| B | rộng 64 / 14,7 nghìn thế | +38 [+9; +69] | +12 [−16; +40] |
| C | rộng 32 / 103 nghìn thế | +85 [+54; +117] | +81 [+49; +117] |
| D | rộng 64 / 103 nghìn thế | +74 [+40; +109] | +65 [+37; +96] |
| **E** | **rộng 32 / 1,05 triệu thế** | **+131 [+98; +166]** | **+96 [+69; +127]** |
| NE | bảng điểm vị trí tuyến tính (ridge) | | −72 [−104; −40] |

So với Fairy-Stockfish Skill Level 5 (10 + 0,1): N hơn +10 [−19; +40], **E hơn +158 [+119; +200]**.

**Kết luận:**
- Thêm dữ liệu giúp rõ rệt; tăng độ rộng 32 → 64 thì không.
- Chỉ số offline (MAE, regret) dự đoán Elo kém, nên thước đo quyết định là đấu thật.
- Kết quả theo đồng hồ phụ thuộc tốc độ máy, chỉ so được trong cùng một lần chạy.

Chi tiết: [research/distill](research/distill/).

### Sau báo cáo: search mới và NNUE riêng

| Thay đổi | So với | ΔElo (10 + 0,1, SPRT) |
|---|---|---|
| Search null move + LMR (cờ 24), mạng E | Search cũ, mạng E | **+77 [+46; +109]** |
| Thêm "không giảm LMR ở nút PV" (cờ 88) | Cờ 24 | −20 [−38; −1], bỏ |
| **NNUE riêng `x128b1_l50`** (train trên 32,8M thế px0), cờ 24 | E, cờ 24 | **+83 [+53; +114]** |

Mỗi dòng đo trên một máy khác nhau, nên không cộng thẳng các con số. Chi tiết: [research/search](research/search/), [research/nnue](research/nnue/).

## Chơi thử

### Mở giao diện

**Windows x64, Python 3.10+:** nhấp đúp [CHOI_NGAY.bat](CHOI_NGAY.bat). Script tự chuẩn bị NumPy nếu thiếu và mở bàn cờ tại **http://127.0.0.1:8766**. Giữ cửa sổ terminal mở trong lúc chơi; nhấn `Ctrl+C` trong terminal để dừng.

Hoặc mở terminal tại **thư mục gốc repo** và chạy (Windows/Linux x64):

```sh
python -m pip install -r requirements.txt
python -X utf8 engine/ladder_live.py --bot N --skill 5 --open
```

Nếu trình duyệt không tự mở, truy cập địa chỉ trên. Sau khi cập nhật UI, dừng và chạy lại chương trình, rồi nhấn **Ctrl+F5** trên trình duyệt. Không mở trực tiếp `engine/ladder_board.html`: bàn cờ cần server Python để xử lý nước đi.

Giao diện dùng bàn gỗ, quân đỏ/đen, chữ Hán và dấu sông/cung tướng. Font quân cờ được đóng gói trong `engine/assets/`, không cần tải font từ Internet; bố cục tự điều chỉnh trên màn hình nhỏ.

### Chơi với bot

1. Trong **Chế độ chơi**, chọn **Tôi cầm quân Đỏ** hoặc **Tôi cầm quân Đen**, rồi bấm **Ván mới**.
2. Đỏ đi trước. Nếu cầm Đen, bàn cờ tự xoay để quân Đen ở phía bạn và bot đi nước đầu.
3. Bấm một quân của bạn để chọn; các chấm xanh là vị trí có thể đi. Bấm một vị trí được đánh dấu để đi hoặc ăn quân. Bot tự trả lời sau nước của bạn.
4. Bấm lại quân đang chọn hoặc nhấn `Esc` để bỏ chọn. Có thể dùng phím mũi tên để di chuyển tiêu điểm trên bàn, `Enter` hoặc phím cách để chọn quân/vị trí.
5. Khung xanh đánh dấu nước vừa đi. Cột **Nước đã đi** lưu lịch sử; **Ván mới** bắt đầu lại ván với chế độ đang chọn.

Muốn xem hai bot đấu nhau, chọn **Xem bot thi đấu** → **Ván mới**, rồi bấm **Đi một nước** hoặc **Tự động**. Bấm **Tạm dừng** để ngừng tự động sau nước đang tính.

### Luật đi quân cơ bản

Hai bên luân phiên đi một nước, quân đặt trên giao điểm. Mục tiêu là chiếu bí tướng đối phương; không được đi nước khiến tướng mình bị chiếu hoặc hai tướng nhìn thẳng nhau trên cùng cột không có quân chắn.

| Quân | Cách đi |
|---|---|
| Tướng `帥` / `將` | Một bước ngang hoặc dọc, trong cung 3×3 |
| Sĩ `仕` / `士` | Một bước chéo, trong cung |
| Tượng `相` / `象` | Hai bước chéo, không qua sông; bị chặn nếu có quân ở điểm giữa |
| Mã `馬` | Một bước thẳng rồi một bước chéo ra ngoài; bị chặn nếu có quân ở chân mã |
| Xe `車` | Ngang hoặc dọc, bao nhiêu bước cũng được nếu không có quân chắn |
| Pháo `炮` | Đi như Xe khi không ăn; khi ăn phải nhảy qua đúng một quân làm ngòi |
| Tốt `兵` / `卒` | Tiến một bước; qua sông được đi ngang một bước, không được lùi |

Không còn nước hợp lệ thì thua, kể cả khi không bị chiếu. Bản demo xử lý hòa khi lặp thế hoặc đạt giới hạn lượt; chưa phân xử đầy đủ trường chiếu/trường tróc.

### Chọn bot và tốc độ

Lệnh mặc định dùng bot **N**, thời gian suy nghĩ **500 ms/nước**. Để chơi với bot E của báo cáo:

```sh
python -X utf8 engine/ladder_live.py --bot N+32 --student research/distill/results/selected/cellE_v2.bin --open
```

Thêm `--ms 1000` để bot nghĩ một giây mỗi nước, hoặc `--port 8767` nếu cổng mặc định đang được dùng. `--skill 5` là mức của Fairy trong chế độ **Xem bot thi đấu**, không đổi sức mạnh XiangqiLab khi bạn chơi với bot.

Lần đầu đấu Fairy-Stockfish, chương trình tải bản 14 từ GitHub Releases và kiểm tra SHA-256. Hướng dẫn chạy giải Elo, danh sách các bản bot và cách build native: [engine/README.md](engine/README.md).

## Cấu trúc thư mục

```
├── CHOI_NGAY.bat          demo chơi/xem bot đấu
├── requirements.txt       NumPy (đủ để chơi và đấu giải)
├── engine/                bot: luật, search, đánh giá, UCI, giải đấu, bàn cờ web
│   └── native/            mã C + DLL/SO đã build sẵn (Windows x64, Linux x64)
├── data/                  corpus 26k thế, nhãn Pikafish (bestmove depth 12, điểm depth 8)
├── research/              các thí nghiệm theo thứ tự thời gian (xem research/README.md)
│   ├── move_ordering/     1. học thứ tự xét nước (C1/C2)
│   ├── eval_pilot/        2. pilot mạng 32 chiều, offline
│   ├── eval32/            3. đưa mạng vào N lần đầu: −92 Elo, chẩn đoán
│   ├── distill/           4. báo cáo chính: lưới A–E
│   ├── search/            5. giữ TT, null move, LMR
│   └── nnue/              6. NNUE riêng + dữ liệu px0 (đang làm)
├── runs/                  toàn bộ ván đấu (JSON từng ván + config + report)
└── tools/                 engine ngoài và Zig (không có trong git, tải khi cần)
```

## Tái lập kết quả chính

    pip install -r research/requirements.txt
    python research/eval32/download_teacher.py      # Pikafish 2026-09-06 vào tools/ (chỉ cần khi gán nhãn lại)
    sh research/distill/run_final.sh                # holdout + 3 giải cuối → runs/final-*
    python -B research/distill/final_summary.py

`run_final.sh` dùng các blob đã chọn trong `research/distill/results/selected/`, không cần train lại. Các giải đã có sẵn trong `runs/`. Chạy lại cùng thư mục chỉ tiếp tục những ván còn thiếu.

## Không có trong git

| Đường dẫn | Lý do | Cách lấy lại |
|---|---|---|
| `tools/` | Pikafish, Fairy-Stockfish (GPL-3.0), file NNUE ~50 MB, Zig | `research/eval32/download_teacher.py`; Fairy tự tải; `pip install ziglang==0.13.0` |
| `research/distill/results/expanded2_*`, `width_E_prepared.pt` | ~900 MB dữ liệu ô E | `research/distill/run_cell_e.sh` |
| `research/nnue/data/` | Tensor đã mã hóa, dữ liệu px0 nhiều GB | `research/nnue/encode.py`; `research/nnue/download_px0.py` (Kaggle `pikacat/px0data`) |
| `engine/native/local/` | Bản build riêng cho CPU từng máy (`-march=native`) | `research/team_jobs/run.py setup` |

## Nguồn tham khảo

[Pikafish](https://github.com/official-pikafish/Pikafish) (teacher gán nhãn), [Fairy-Stockfish](https://github.com/fairy-stockfish/Fairy-Stockfish) (đối thủ), [bullet](https://github.com/jw1912/bullet) và [nnue-pytorch](https://github.com/official-stockfish/nnue-pytorch) (tài liệu NNUE), [perft Xiangqi](https://www.eglebbk.dds.nl/program/chess-perft.html). Repo không phân phối lại binary hay mạng của các dự án trên.
