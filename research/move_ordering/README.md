# Thí nghiệm 1 · Học thứ tự xét nước cho alpha–beta (C1/C2)

Đây là phần đầu tiên của dự án, trước khi chuyển sang so sánh hàm đánh giá. Câu hỏi đặt ra: một bảng điểm học từ nhãn bestmove của Pikafish có giúp alpha–beta cắt sớm hơn, tức là duyệt ít nút hơn, so với ordering viết tay hay không. Code luật, search và model dùng chung nằm trong `engine/`. Thư mục này chứa phần train, benchmark và giao diện riêng của thí nghiệm.

## Chạy

Trên Windows có Python 3.10+, nhấp đúp **train.bat**. Trên Linux/macOS, chạy **bash train.sh**. Script dùng NumPy có sẵn, hoặc tự cài vào `.venv` trong thư mục này. Chỉ cần CPU. Lần chạy mặc định dùng nhãn Pikafish đã đóng gói trong `data/`, không cần tải engine. Máy đã có NumPy có thể chạy offline:

~~~bash
cd research/move_ordering
python run.py train
python run.py ui          # mở http://127.0.0.1:8765
~~~

- Kết quả ghi vào `runs/main/` ở gốc repo. Mở `runs/main/report.html` để xem.
- Trên giao diện: bấm quân của bên đến lượt, bấm ô đích, rồi bấm **Bot đi**. Có thể nhập FEN, lùi nước, so sánh bốn phiên bản, hoặc bấm một trong năm nước đầu để tô ô đi/ô đến.

## Dữ liệu (trong `data/` ở gốc repo)

- **26.000 thế riêng biệt** (`positions.jsonl.gz`), lấy từ ván tự đấu của chính bộ luật. Chính sách đi quân: tham ăn/điều quân ở độ sâu 1, cộng nhiễu và 30% khám phá. Phân bố trình độ và phong cách vì vậy khác kỳ phổ người thật.
- Chia theo ID ván trước khi lấy mẫu. Train 20.549, validation 2.725, test 2.726 thế. Mỗi cặp thế + bên đi chỉ xuất hiện một lần.
- **Nhãn Pikafish UCI depth 12** (`teacher.jsonl.gz`) cho 20.000 thế train và 1.000 thế validation. Engine chạy 1 thread mỗi tiến trình và reset giữa các thế. Dòng đầu file ghi commit, SHA-256 executable, NNUE, corpus và độ sâu. Thế test không tham gia gán nhãn, chọn mô hình hay cập nhật trọng số.
- C1 chỉ học khi bestmove không phải nước ăn quân và có ít nhất hai ứng viên không ăn quân. Số mẫu thực học nằm trong `validation.json`.

## Bốn cách xếp nước

| Bản | Cách xếp |
|---|---|
| **A** | Theo thứ tự sinh nước |
| **B** | Nước TT → nước ăn (MVV–LVA) → hai killer mỗi tầng → history heuristic |
| **C1** | Như B cho ba nhóm đầu. Ở nút còn depth ≥ 2, xếp phần nước yên lặng còn lại bằng điểm học. Điểm = trọng số (quân, ô đi, ô đến) + 5 đặc trưng nhị phân (chiếu, ô đến bị tấn công, ô đến được bảo vệ, thoát nguy, vượt sông). Train bằng softmax cross-entropy với Adam, thử hai hệ số L2, chọn theo validation loss |
| **C2** | Khởi tạo từ C1 rồi tinh chỉnh bằng contextual bandit (REINFORCE, baseline 0,25). Phần thưởng = 1 khi nước được chọn cắt beta ngay. Mặc định 32 thế train, 3 vòng |

Benchmark so sánh ở độ sâu cố định, cửa sổ gốc đầy đủ, cùng hàm đánh giá. Chế độ chơi theo thời gian dùng thêm quiescence 3 lượt.

## Đầu ra trong `runs/main`

| File | Nội dung |
|---|---|
| `C1.npy`, `C2.npy` | Trọng số sau học bắt chước và sau bandit |
| `validation.json` | Số mẫu hợp lệ, chỉ số theo epoch và hệ số L2 |
| `bandit.json` | Số quyết định được xét và số cutoff tức thì mỗi vòng |
| `benchmark.csv`, `benchmark.json` | Từng thế: điểm gốc, nước chọn, thứ tự xét, thời gian, số nút, cutoff |
| `summary.json`, `report.html` | Tổng số nút/thời gian; tỉ lệ cắt ngay ở nước đầu; hạng trung bình của nước gây cắt |
| `run.json`, `benchmark_config.json` | Cấu hình train, danh tính dữ liệu/teacher, cấu hình benchmark |

## Các lệnh khác (chạy trong thư mục này)

~~~bash
python run.py train --train-size 500 --val-size 100 --epochs 2 --rounds 1 --bandit-size 5 --out ../../runs/pilot   # chạy thử nhanh
python run.py bench --depth 3 --test-size 50 --repeats 3                                                     # benchmark lại
python run.py arena --pairs 2 --seconds 2                                                                    # B đấu C2
python run.py train --relabel --engine /path/to/pikafish --net /path/to/pikafish.nnue --teacher-depth 12 --out ../../runs/relabel
python prepare_labels.py --out ../../data/rebuilt.jsonl.gz                                                  # tạo lại gói nhãn
python run.py smoke                                                                                          # kiểm đường ống, teacher nội bộ depth 1
python ../../engine/verify.py                                                                                # perft, minimax, make/undo
~~~

## Lần chạy mẫu: `pilot/`

`pilot/` là lần chạy nhỏ để kiểm tra cài đặt: 500 thế train, 100 validation (sau lọc còn 404/76), 2 epoch, 1 vòng bandit trên 8 thế, benchmark depth 3 trên 50 thế. Cả bốn bản cho điểm gốc giống nhau trên 50/50 thế. Mở demo bằng `python run.py ui --out pilot`. `engine/ladder_verify.py` cũng dùng `pilot/C1.npy`.

Trước khi đóng gói, bộ sinh nước đã khớp perft 1–4 và khớp danh sách nước của pyffish trên 2.000 thế, minimax đã được đối chiếu vét cạn trên 20 thế.

Nguồn: [Pikafish](https://github.com/official-pikafish/Pikafish), [điều khoản NNUE](https://github.com/official-pikafish/Networks), [Fairy-Stockfish](https://github.com/fairy-stockfish/Fairy-Stockfish), [perft Xiangqi](https://www.eglebbk.dds.nl/program/chess-perft.html).
