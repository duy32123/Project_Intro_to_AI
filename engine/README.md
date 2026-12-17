# engine/ · Bot cờ tướng XiangqiLab

Thư mục này chứa toàn bộ phần bot: luật chơi, tìm kiếm, hàm đánh giá, giao thức UCI, giải đấu Elo và bàn cờ chơi trực tiếp. Mọi thí nghiệm trong `research/` đều import từ đây. Các lệnh dưới đây chạy từ **thư mục gốc của repo**.

## Chơi thử

Trên Windows x64 có Python 3.10+, nhấp đúp `CHOI_NGAY.bat` ở thư mục gốc. Trên Linux x64 hoặc máy đã có NumPy:

    python -X utf8 engine/ladder_live.py --bot N --skill 5 --open

Mở http://127.0.0.1:8766 và giữ terminal đang chạy. Chọn **Xem bot thi đấu → Ván mới**, rồi **Đi một nước** hoặc **Tự động** để xem XiangqiLab đấu Fairy-Stockfish. Muốn tự chơi, chọn **Tôi cầm quân Đỏ** hoặc **Tôi cầm quân Đen** rồi **Ván mới**; bấm quân và vị trí được đánh dấu để đi. Cầm Đen thì bàn tự xoay và bot đi trước. Bàn live dùng 500 ms mỗi nước (`--ms`). Hướng dẫn đầy đủ và luật cơ bản: [README gốc](../README.md#chơi-thử).

UI có nền gỗ, quân đỏ/đen và font chữ Hán đi kèm trong `assets/`; font hoạt động offline. Sau khi cập nhật UI, chạy lại server và nhấn **Ctrl+F5** để nạp bản mới.

Muốn chơi với bot E của báo cáo (N + mạng w32 học từ 1M thế):

    python -X utf8 engine/ladder_live.py --bot N+32 --student research/distill/results/selected/cellE_v2.bin --open

Lần đầu gặp Fairy cần mạng để tải từ GitHub Releases và kiểm tra SHA-256. Cũng có thể trỏ tới bản đã tải bằng `--fairy PATH`. Windows x64 và Linux x64 có sẵn thư viện native. Trên nền tảng khác, build lại từ `native/*.c` (xem dưới), hoặc dùng `--bot B` để chạy Python thuần.

## Các phiên bản bot

| Tên | Cấu hình |
|---|---|
| B | Alpha–beta Python, đánh giá viết tay, iterative deepening, quiescence, TT gợi ý nước |
| E | B với bảng điểm vị trí học bằng hồi quy từ điểm Pikafish |
| F / FE | Thay riêng bộ sinh nước và kiểm tra tấn công bằng C; FE có thêm bảng điểm học |
| FT / FTE | F/FE dùng thêm điểm exact/lower/upper trong TT Python |
| **N** / NE | Search C của nhóm: negamax, PVS, sâu dần, quiescence, hash/capture/killer/history, TT lưu cả loại cận. N giữ bảng viết tay, NE dùng bảng học |
| N-scale / **N+32** | Search N, điểm tĩnh = 5/8 × N (+ phần dư từ mạng nhỏ nạp bằng `--student BLOB`) |
| NL / NLE | N/NE cộng bảng xếp nước yên lặng học từ nhãn bestmove |
| C1L / C2L | Bản Python với lazy ordering, cần checkpoint C1/C2 của `research/move_ordering` |

Chú ý: tên `N+32` chỉ là "N + mạng residual". Mạng cụ thể tùy blob truyền vào `--student`. Mặc định là `research/eval32/selected/student32.bin` (V1, bản đầu tiên, yếu hơn N). Bản E của báo cáo là `research/distill/results/selected/cellE_v2.bin`.

So sánh **B–F** để tách chi phí sinh nước, **F–FT** để đo TT, **N–NE** để đo bảng học, **N–NL** để đo bảng xếp nước.

## Chạy một giải Elo

    python engine/ladder_match.py --bots N --skills 5 --pairs 50 --base 10 --inc 0.1 --out runs/elo-N
    python engine/ladder_match.py --bots N NE --skills --pairs 50 --base 10 --inc 0.1 --out runs/elo-eval
    python engine/ladder_report.py runs/elo-N runs/elo-eval --out runs/final/index.html

- Mỗi cặp là một thế khai cuộc đánh hai ván đổi màu.
- Đồng hồ là **10 giây cho mỗi bên cả ván**, cộng 0,1 giây sau mỗi nước.
- `--skills` là Skill Level của Fairy-Stockfish; `-5` hiển thị là `Fairy-5`. Fairy chạy 1 luồng, hash 16 MB, `Use NNUE=false`.
- `--jobs K` chạy K cặp song song. Kết quả đồng hồ phụ thuộc tốc độ CPU, nên chỉ so sánh trong cùng một lần chạy.
- Mỗi ván được lưu thành JSON (FEN, nước đi, kết quả, lý do kết thúc, đồng hồ). Chạy lại cùng lệnh để tiếp tục giải. Nếu đổi binary, model, đồng hồ hoặc code, chọn thư mục `--out` mới.

**Luật giải:** hòa khi lặp thế 3 lần hoặc đủ 160 lượt; thua khi hết giờ hoặc hết nước hợp lệ. Chưa phân xử đầy đủ trường chiếu/trường tróc.

**Đọc Elo:** ΔElo = 400 · log10(p / (1 − p)), với p = (thắng + 0,5 × hòa) / số ván. Khoảng tin cậy lấy theo cặp khai cuộc, không coi hai ván đổi màu là độc lập.

## File trong thư mục

| File | Vai trò |
|---|---|
| `board.py` | Luật cờ 10×9, sinh nước, Zobrist, perft, bảng điểm vị trí viết tay |
| `search.py`, `model.py` | Search Python và đặc trưng/bộ xếp nước học được (dùng bởi B, C1L/C2L) |
| `dataset.py` | Tải corpus `data/positions.jsonl.gz`, lấy mẫu theo giai đoạn; chạy trực tiếp để sinh lại corpus |
| `teacher.py` | Worker UCI cho Pikafish (gán nhãn). Định nghĩa `ROOT` (gốc repo) và `ENGINE` (thư mục này) |
| `ladder_uci.py` | Bot chạy như một engine UCI; mọi phiên bản trong bảng trên |
| `ladder_match.py` | Giải đấu theo cặp khai cuộc, đồng hồ, Fairy-Stockfish |
| `ladder_live.py`, `ladder_board.html` | Bàn cờ web chơi trực tiếp |
| `ladder_report.py`, `ladder_report_template.html` | Gộp nhiều giải thành một trang HTML |
| `ladder_tree.py`, `ladder_tree32.py` | Nạp search C (N) và search C + mạng residual (N-scale/N+32) qua ctypes |
| `ladder_fast.py`, `ladder_tt.py` | Bộ sinh nước C cho bản F, TT có cận cho bản FT |
| `ladder_eval.py`, `ladder_weights.json` | Bảng điểm vị trí học (E/NE): ridge regression trên điểm Pikafish depth 8 (`data/ladder_scores.jsonl.gz`) |
| `ladder_table.py`, `ladder_table.npy` | Bảng xếp nước yên lặng (NL) học từ nhãn bestmove depth 12 |
| `verify.py`, `ladder_verify.py` | Kiểm thử: perft, minimax, make/undo; khớp Python/C, UCI stop, quản lý đồng hồ |
| `native/` | Mã C và thư viện đã build sẵn (bảng dưới) |

## native/

| File | Nạp bởi | Ghi chú |
|---|---|---|
| `movegen.c` → `windows-x64.dll`, `linux-x64.so` | `ladder_fast.py` | Bộ sinh nước C |
| `tree.c` → `windows-x64-tree.dll`, `linux-x64-tree.so` | `ladder_tree.py` | Search N |
| `tree_eval32.c` + `eval32.h` → `windows-x64-tree32.dll` | `ladder_tree32.py` | N + mạng w32; bản `-check` dựng lại accumulator ở mọi lần đánh giá (chỉ để kiểm thử, bật bằng `XQLAB_EVAL32_VERIFY=1`) |
| `tree_eval64.c` + `eval64.h` → `windows-x64-tree64.dll` | `ladder_tree32.py` (width 64) | Sinh bởi `research/distill/build_w64.py` |
| `xtree.c` → `windows-x64-xtree*.dll` | `research/search/xtree.py` | Search thử nghiệm (giữ TT, null move, LMR). `xtree.dll`: bản đã kiểm `flags=0 == N`; `xtree-dev.dll`: bản dùng cho trận N1b; `xtree-nl.dll`: build từ `xtree.c` hiện tại (null + LMR) |
| `xnet.h` | (chưa dùng) | NNUE SCReLU kiểu bullet cho `research/nnue` |

Build lại:

    # Linux
    cc -O3 -shared -fPIC engine/native/tree.c -o engine/native/linux-x64-tree.so
    cc -O3 -shared -fPIC engine/native/movegen.c -o engine/native/linux-x64.so
    # Windows (Zig 0.13: tools/zig-0.13 hoặc pip install ziglang==0.13.0)
    zig cc -O3 -target x86_64-windows-gnu -shared engine/native/tree.c -o engine/native/windows-x64-tree.dll
    python research/eval32/build.py          # tree32; thêm --checked cho bản -check
    python research/distill/build_w64.py     # tree64
    python research/search/xtree.py build    # xtree

## Huấn luyện lại các bảng nhỏ

- `python engine/ladder_eval.py`: học lại bảng E/NE. Thêm `--collect` để gán lại nhãn bằng Pikafish. Đây là distillation điểm số; Texel tuning theo kết quả ván là mục tiêu khác.
- `python engine/ladder_table.py`: học lại bảng NL từ `data/teacher.jsonl.gz`.
- `python engine/verify.py` và `python engine/ladder_verify.py`: kiểm thử trước khi đấu.

Nguồn đối chiếu: [Fairy-Stockfish 14](https://github.com/fairy-stockfish/Fairy-Stockfish/releases/tag/fairy_sf_14), [quy ước UCI biến thể](https://github.com/fairy-stockfish/chess-variant-standards), [Pikafish](https://github.com/official-pikafish/Pikafish).
