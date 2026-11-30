# Hai việc chạy trên máy mạnh hơn (SPRT LMR + chuyển đổi px0)

> **Đã chạy xong (2026-11-29).** Kết quả: nhánh `ket-qua-team-jobs` (việc 1–2) và `ket-qua-viec3` (việc 3); tóm tắt ở `research/nnue/PLAN.md`. Hướng dẫn dưới đây giữ lại để chạy lại.

Hai nhánh kết quả đã được gộp. Các log và manifest trùng tên được giữ nguyên theo máy tại `research/team_jobs/logs/ket-qua-team-jobs/`, `research/team_jobs/results/ket-qua-team-jobs/` và hai thư mục tương ứng `ket-qua-viec3/`. Các file tên chung trực tiếp trong `logs/` và `results/` giữ bản của việc 1–2; kết quả train và mạng của việc 3 nằm ở `results/big/`. `research/search/results/progress.log` chứa các dòng tiến độ của cả hai máy.

> **Việc 4 (học từ ván đấu của bot):** xem [VIEC4_HOC_TU_VAN_DAU.md](VIEC4_HOC_TU_VAN_DAU.md).
>
> **Việc 5 (gói cải tiến search, SPRT từng kỹ thuật):** xem [VIEC5_GOI_SEARCH.md](VIEC5_GOI_SEARCH.md).
>
> **Bạn được giao việc 3 (thí nghiệm lớn: train NNUE trên px0)?** Đọc [VIEC3_THI_NGHIEM_LON.md](VIEC3_THI_NGHIEM_LON.md) thay cho file này.

Tài liệu này dành cho bạn trong nhóm chạy hộ hai việc. Không cần hiểu code: làm lần lượt các bước dưới đây, mọi lệnh chạy **từ thư mục gốc của repo**. Cả hai việc đều chạy lại được: nếu bị ngắt (Ctrl+C, mất điện, mất mạng), chạy lại đúng lệnh cũ thì nó làm tiếp, không mất phần đã xong.

| Việc | Làm gì | Thời gian ước tính | Kết quả gửi lại |
|---|---|---|---|
| 1. SPRT | Cho 2 bản bot (cùng mạng E) đấu nhau ở 10 s + 0,1 s/nước để xem "không giảm LMR ở nút PV" (cờ 88) có mạnh hơn search hiện tại (cờ 24) không | 10–35 phút, tối đa 400 ván | Vài trăm file JSON nhỏ |
| 2. px0 | Tải bộ dữ liệu công khai Pika Xiangqi Zero (11,1 GB) và lọc thành các shard để train mạng | Tải: tùy mạng. Chuyển đổi: khoảng 30–40 phút trên máy 16 luồng | 1 file `px0_manifest.json`. Shard (khoảng 5 GB) **giữ lại trên máy, không đẩy lên git** |

## 0. Cần có

- Windows 10/11 64-bit (đã kiểm tra) hoặc Linux x86-64 (có hỗ trợ nhưng chưa chạy thử).
- Python 3.10–3.12 (đã kiểm tra với 3.11). Kiểm tra bằng `python --version`.
- Ổ đĩa trống **khoảng 18 GB**: data.bin 11,1 GB và shard khoảng 5,1 GB.
- Internet để tải 11,1 GB (Kaggle, không cần tài khoản).
- **Trong lúc chạy SPRT (việc 1), không dùng máy cho việc nặng** (game, render, train, mở nhiều tab). Kết quả ván theo đồng hồ phụ thuộc vào việc CPU có rảnh không.
- Laptop: cắm sạc, chọn chế độ năng lượng "Best performance", tắt chế độ ngủ (Settings → System → Power → Screen and sleep → Never) trong lúc chạy.

## 1. Lấy code và cài thư viện

```
git pull
python -m venv .venv
.venv\Scripts\activate            (Linux: source .venv/bin/activate)
python -m pip install -r research/requirements.txt
```

`research/requirements.txt` cài NumPy, SciPy, PyTorch và Zig 0.13 (trình biên dịch C, khoảng 50 MB). Việc 2 chỉ dùng PyTorch để ghi file, nên bản CPU là đủ. Nếu tải PyTorch quá lâu, có thể cài bản CPU nhỏ hơn trước: `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`, rồi chạy lại lệnh trên.

Từ bước này trở đi, luôn kích hoạt `.venv` trước khi chạy lệnh.

## 2. Kiểm tra máy

```
python -B research/team_jobs/run.py check
```

Mọi dòng phải là `ok`. Dòng nào có `!!` thì sửa theo hướng dẫn trên dòng đó.

**Chọn số job cho việc 1 (`--jobs`) = số nhân vật lý hiệu năng cao (P-core)**, không phải số luồng:

| CPU | `--jobs` |
|---|---|
| AMD Ryzen (ví dụ 7 7840HS: 8 nhân, 16 luồng) | 8 |
| Intel đời 12–14 hoặc Core Ultra (có P-core và E-core) | **chỉ đếm P-core**: i5-12450H = 4, i7-13620H / 13700H = 6, i7-14700HX / i9-13900HX = 8 |
| Intel đời cũ (không có E-core) | số nhân |

Không rõ thì xem Task Manager → Performance → CPU ("Cores"), hoặc tra tên CPU trên trang của Intel/AMD. Nếu vẫn phân vân, chọn số nhỏ hơn: ít job chỉ làm chạy lâu hơn, còn quá nhiều job làm kết quả sai.

## 3. Chuẩn bị engine (khoảng 1 phút)

```
python -B research/team_jobs/run.py setup
```

Lệnh này:

1. build engine C riêng cho CPU của máy này vào `engine/native/local/`. Thư mục đó đã bị git bỏ qua; **không commit nó**, vì file build chỉ chạy đúng trên máy đã build;
2. kiểm tra mạng nơ-ron trong C khớp từng bit với bản Python (9.168 lần đánh giá);
3. chạy bench cố định và so với chữ ký đo trên máy gốc.

Kết quả đúng phải kết thúc bằng:

```
flags=24 depth=7 signature=ae6c70cb72c5a3fe nodes=1897748 ...
flags=88 depth=7 signature=08aeba7cc4e97101 nodes=4988222 ...
bench signatures match the reference machine (same search, node for node)
setup done -> research/team_jobs/results/setup.json
```

Khi `setup` chạy bên trong một việc (`big`, `dagger`, `search`, `flagtest`), `setup.json` được ghi vào thư mục kết quả của việc đó (ví dụ `results/flagtest/setup.json`), nên không ghi đè file chung của máy khác. Engine chỉ được build lại khi mã nguồn đổi; dấu kiểm nằm ở `engine/native/local/*.stamp.json`. Zig build ra file khác nhau mỗi lần, nên nếu build lại thì một SPRT dở dang không chạy tiếp được.

Nếu báo `!! bench ... expected ...` thì **dừng lại, đừng chạy SPRT**. Gửi file `research/team_jobs/logs/setup.log` cho nhóm.

## 4. Chạy

**Cách A, chạy tất cả bằng một lệnh** (khuyến nghị; thay 8 bằng số job đã chọn ở bước 2):

```
python -B research/team_jobs/run.py all --jobs 8
```

Thứ tự: setup → SPRT, **trong lúc đó tải px0 song song** (việc tải hầu như không tốn CPU) → chờ tải xong → chuyển đổi. Nếu mạng chậm hoặc muốn cẩn thận, thêm `--sequential` để chỉ tải sau khi SPRT xong.

**Cách B, chạy từng việc:**

```
python -B research/team_jobs/run.py sprt --jobs 8        # việc 1
python -B research/team_jobs/run.py download             # tải data.bin vào research/nnue/data/px0/
python -B research/team_jobs/run.py convert              # việc 2 (mặc định dùng số luồng - 2 worker)
```

Không chạy `convert` cùng lúc với `sprt`: chuyển đổi chiếm hết CPU, làm sai kết quả SPRT.

Màn hình trong lúc chạy:

- SPRT in từng ván, ví dụ `37/400 NOPV vs NL: 1-0 (...)`. Sau mỗi cặp ván có dòng `SPRT pairs 18 score 0.528 LLR +0.41 [-2.94, 2.94]`. Khi LLR vượt +2,94 hoặc dưới −2,94 thì dừng sớm. Có thể chạy hết 200 cặp mà không vượt ngưỡng; khi đó kết luận là "inconclusive", vẫn là kết quả hợp lệ.
- Tải in tiến độ GB và tốc độ MB/s, khoảng 15 giây một lần.
- Chuyển đổi in `5000 games, train ..., 230 games/s` sau mỗi 5.000 ván, tổng khoảng 438.000 ván.

Mọi output cũng được ghi vào `research/team_jobs/logs/`.

## 5. Kết quả trông thế nào

Cuối SPRT có dòng tóm tắt:

```
SPRT: 60/80/52, +14 Elo [-12, 40], H0 accepted (no gain)
```

(Ví dụ minh họa, không phải kết quả thật.) Thắng/hòa/thua là của cờ 88. Kết luận là `H1 accepted (candidate gains)`, `H0 accepted (no gain)` hoặc `inconclusive`. Kết quả nào cũng có ích, không cần chạy lại.

Cuối chuyển đổi:

```
convert: 438xxx games -> train ~34000000 (17 shards), val ~700000, NN min
```

## 6. Gửi kết quả lại

Chỉ gửi các thư mục nhỏ sau, đẩy lên một **nhánh riêng** (đừng đẩy thẳng vào `main`, chủ repo sẽ tự gộp):

```
git checkout -b ket-qua-team-jobs
git add research/team_jobs/results research/team_jobs/logs runs/sprt-E-nopv-vs-nullLMR research/search/results/progress.log
git commit -m "Team jobs: SPRT flags 88 vs 24 and px0 conversion manifest"
git push -u origin ket-qua-team-jobs
```

**Không** `git add .`, **không** thêm `research/nnue/data/` (data.bin và shard; dữ liệu px0 theo giấy phép ODbL, không được phát hành lại) và **không** thêm `engine/native/local/`. `.gitignore` đã chặn sẵn, nhưng cẩn thận vẫn hơn.

Shard nằm ở `research/nnue/data/px0/train_*.pt` và `val_*.pt`. **Đừng xóa**: bước tiếp theo (train mạng thử) sẽ cần đến. Nhóm sẽ quyết định train trên máy này hay chép shard qua Drive.

## Xử lý sự cố

| Hiện tượng | Cách xử lý |
|---|---|
| `python` không chạy, hoặc mở Microsoft Store | Cài Python 3.11 từ python.org, tick "Add python.exe to PATH" |
| `No module named numpy/torch` | Chưa kích hoạt `.venv`, hoặc chưa chạy bước 1 |
| `Zig not found` | `python -m pip install ziglang==0.13.0` |
| Build báo lỗi C | Gửi `logs/setup.log`. Không sửa `xtree.c` |
| `Clock games: at most one job per physical core` | Giảm `--jobs` |
| `Configuration changed. Choose a fresh --out.` | Code hoặc file build đã đổi giữa hai lần chạy SPRT (ví dụ sau `git pull` có thay đổi trong `engine/native/`). Báo nhóm; đừng xóa ván cũ |
| Tải bị ngắt hoặc dừng ở `attempt N` | Chạy lại `download`; nó tải tiếp từ chỗ dở |
| `data.bin has ... bytes, expected 11115786240` | File chưa tải xong: chạy lại `download` |
| `shards already in ...` | Đã chuyển đổi một lần rồi. Muốn làm lại từ đầu: `run.py convert --force` |
| Máy rất nóng hoặc chậm khi chuyển đổi | Giảm worker: `run.py convert --force --workers 6` |
| Báo hết RAM khi chuyển đổi | Giảm worker như trên. Cần khoảng 0,5 GB mỗi worker cộng 2 GB |

## Ghi chú cho nhóm

- Vì sao lại là cờ 88 với cờ 24: cờ 24 (null move + LMR) đã thắng search cũ +77 Elo [46; 109] (`runs/sprt-E-nullLMR-vs-base`). Cờ 64 tắt giảm độ sâu LMR ở nút PV (beta − alpha > 1), như các engine lớn vẫn làm. SPRT [0; 10] Elo, α = β = 0,05, khai cuộc A + B (tối đa 200 cặp, mỗi khai cuộc đánh hai màu).
- Máy này nhanh hơn máy gốc nên mỗi nước search sâu hơn. Kết quả chỉ so sánh trong cùng lần chạy, không ghép với các trận cũ.
- Dữ liệu px0: Kaggle `pikacat/px0data`, từ dự án Pika Xiangqi Zero (Pikafish), giấy phép ODbL. Bộ lọc: bỏ 16 nước đầu, bỏ thế đang bị chiếu, bỏ thế mà nước tốt nhất là ăn quân. Ván có id chia hết cho 50 vào tập validation. Nhãn: `q` (kỳ vọng của MCTS) và `result` (kết quả ván), cả hai theo bên đi.
- Script: `run.py` (điều phối), `research/search/xmatch.py` (SPRT), `research/nnue/download_px0.py`, `research/nnue/convert_px0.py`. Tham chiếu từ máy gốc nằm ở `reference.json`.
