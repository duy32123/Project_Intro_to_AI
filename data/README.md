# data/

| File | Nội dung | Dùng bởi |
|---|---|---|
| `positions.jsonl.gz` | 26.000 thế riêng biệt từ ván tự đấu, gồm các trường `fen`, `game`, `ply`, `phase`, `split`. Chia train/validation/test theo ID ván | Mọi thí nghiệm; khai cuộc mặc định của `engine/ladder_match.py` |
| `teacher.jsonl.gz` | Nhãn bestmove Pikafish depth 12 cho 20.000 thế train + 1.000 validation. Dòng đầu ghi commit, SHA-256, NNUE, độ sâu | `research/move_ordering`, `engine/ladder_table.py` |
| `ladder_scores.jsonl.gz` | Điểm Pikafish depth 8 (cp/mate) theo từng FEN | `engine/ladder_eval.py` (bảng E/NE), `research/eval_pilot`, `research/eval32` |

Tạo lại corpus: `python engine/dataset.py data/regenerated.jsonl.gz`. Tạo lại nhãn bestmove: `research/move_ordering/prepare_labels.py`. Dữ liệu lớn hơn của các thí nghiệm sau nằm trong thư mục `results/` của từng thí nghiệm.
