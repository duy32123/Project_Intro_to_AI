# Việc 3 · Thí nghiệm lớn: train NNUE trên toàn bộ px0 rồi đấu với bot E

> **Đã chạy xong (2026-11-29).** Kết quả: nhánh `ket-qua-team-jobs` (việc 1–2) và `ket-qua-viec3` (việc 3); tóm tắt ở `research/nnue/PLAN.md`. Hướng dẫn dưới đây giữ lại để chạy lại.

Tài liệu này dành cho bạn thứ hai trong nhóm. Không cần hiểu code: làm lần lượt từng bước, mọi lệnh chạy **từ thư mục gốc của repo**. Mọi bước đều chạy lại được: bị ngắt (Ctrl+C, mất điện, mất mạng) thì chạy lại **đúng lệnh cũ**, nó bỏ qua phần đã xong và làm tiếp.

## Việc này làm gì

Một lệnh làm hết 5 bước:

| Bước | Việc | Thời gian ước tính (GPU tầm RTX 4060 / 5050) |
|---|---|---|
| 1 | Build engine cho máy này và tự kiểm tra (khớp bit-exact, chữ ký bench) | 1 phút |
| 2 | Tải dữ liệu công khai px0 (11,1 GB) và lọc thành khoảng 34M thế cờ | Tải: tùy mạng. Lọc: 30–60 phút CPU |
| 3 | Train 4 mạng NNUE trên toàn bộ dữ liệu, mỗi mạng 10 epoch | Khoảng 10–20 phút mỗi mạng, tổng 1–1,5 giờ GPU |
| 4 | Lọc nhanh: mỗi mạng đấu 60 ván với bot E (10 s + 0,1 s/nước) | Khoảng 15 phút mỗi mạng ở 8 job |
| 5 | SPRT: mạng có điểm lọc cao nhất đấu với E tới khi có kết luận (tối đa 400 ván) | 10–40 phút |

Tổng cộng khoảng **3–4 giờ**, phần lớn máy tự chạy. Bốn mạng là:

| Tên | Độ rộng | Output bucket | λ (tỉ trọng kết quả ván trong nhãn) |
|---|---|---|---|
| `x128b1_l50` | 128 | 1 | 0,5 |
| `x128b8_l50` | 128 | 8 | 0,5 |
| `x128b8_l25` | 128 | 8 | 0,25 |
| `x256b8_l50` | 256 | 8 | 0,5 |

## 0. Cần có

- Windows 10/11 64-bit (đã kiểm tra) hoặc Linux x86-64 (có hỗ trợ nhưng chưa chạy thử).
- **GPU NVIDIA** có từ 6 GB VRAM (8 GB càng tốt). Không có GPU vẫn chạy được (`--allow-cpu`) nhưng train sẽ mất rất nhiều giờ. GPU ít VRAM thì dữ liệu tự để trong RAM, chậm hơn một chút.
- RAM từ 16 GB. Ổ đĩa trống **khoảng 18 GB**.
- Python 3.10–3.12 (đã kiểm tra với 3.11).
- **Trong lúc chạy bước 4–5 (đấu ván), không dùng máy cho việc nặng.** Kết quả ván theo đồng hồ phụ thuộc vào việc CPU có rảnh không. Bước 2–3 thì dùng máy nhẹ nhàng được.
- Laptop: cắm sạc, chế độ năng lượng "Best performance", tắt chế độ ngủ trong lúc chạy.

## 1. Lấy code và cài thư viện

```
git fetch
git checkout team-jobs
python -m venv .venv
.venv\Scripts\activate            (Linux: source .venv/bin/activate)
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r research/requirements.txt
```

Dòng `torch ... cu128` cài PyTorch **bản có CUDA** (bản mặc định từ pip là bản CPU, không dùng được GPU). `cu128` chạy với mọi card NVIDIA đời mới, kể cả RTX 50xx. Nếu driver quá cũ, cập nhật driver NVIDIA trước.

Từ đây trở đi, luôn kích hoạt `.venv` trước khi chạy lệnh.

## 2. Kiểm tra máy

```
python -B research/team_jobs/run.py check
```

Phải thấy dòng `ok   GPU NVIDIA ...`. Nếu thấy `--   no CUDA GPU visible`, nghĩa là đang dùng bản PyTorch CPU: chạy lại dòng cài `torch ... cu128` ở bước 1.

**Chọn số job (`--jobs`) = số nhân vật lý hiệu năng cao (P-core)**, không phải số luồng:

| CPU | `--jobs` |
|---|---|
| AMD Ryzen (ví dụ 7 7840HS: 8 nhân, 16 luồng) | 8 |
| Intel đời 12–14 hoặc Core Ultra (có P-core và E-core) | **chỉ đếm P-core**: i5-12450H = 4, i7-13620H / 13700H = 6, i7-14700HX / i9-13900HX = 8 |
| Intel đời cũ (không có E-core) | số nhân |

Không chắc thì chọn số nhỏ hơn: ít job chỉ làm chạy lâu hơn, còn quá nhiều job làm kết quả sai.

## 3. Chạy

Thay 8 bằng số job đã chọn:

```
python -B research/team_jobs/run.py big --jobs 8
```

Màn hình trong lúc chạy:

- **Build:** kết thúc bằng `bench signatures match the reference machine`. Nếu báo `!! bench ... expected ...` thì **dừng lại** và gửi `research/team_jobs/logs/setup.log` cho nhóm.
- **Tải:** in số GB đã tải và tốc độ MB/s. **Lọc:** in `5000 games, ..., NNN games/s`, tổng khoảng 438.000 ván.
- **Train:** mỗi epoch in một dòng JSON. Cuối mỗi mạng có `quantisation {...}` và `xnet verify ... equal`, nghĩa là mạng đã được kiểm tra khớp với engine.
- **Lọc nhanh:** sau mỗi mạng có dòng `screen x128b1_l50: W/D/L score 0.xxx (+NN Elo)`.
- **SPRT:** dòng `SPRT pairs ... LLR ...`, dừng sớm khi LLR vượt +2,94 hoặc dưới −2,94.

Cuối cùng có dòng tóm tắt, ví dụ (minh họa, không phải kết quả thật):

```
SPRT x128b8_l50 vs E24: 70/60/50, +35 Elo [5, 66], H1 accepted (candidate gains)
JOB 3 DONE. ...
```

`H1 accepted` nghĩa là mạng mới mạnh hơn E. `H0 accepted` nghĩa là không mạnh hơn. `inconclusive` nghĩa là chưa đủ ván để kết luận. **Kết quả nào cũng có ích, không cần chạy lại.**

## 4. Gửi kết quả lại

Đẩy lên một **nhánh riêng**, không đẩy vào `main`, chủ repo sẽ tự gộp:

```
git checkout -b ket-qua-viec3
git add research/team_jobs/results research/team_jobs/logs runs/big-screen-* runs/sprt-*-vs-E24 research/search/results/progress.log
git commit -m "Job 3: big px0 experiment results"
git push -u origin ket-qua-viec3
```

`results/big/` chứa 4 mạng đã train (mỗi file dưới 1 MB) và `summary.json`, nên cũng cần đẩy lên.

**Không** `git add .`, **không** thêm `research/nnue/data/` (dữ liệu px0 khoảng 16 GB, giấy phép ODbL, không được phát hành lại) và **không** thêm `engine/native/local/`. Giữ lại shard trên máy cho tới khi nhóm báo đã xong.

## Xử lý sự cố

| Hiện tượng | Cách xử lý |
|---|---|
| `No CUDA GPU visible to PyTorch` | Cài lại PyTorch bản CUDA (bước 1), cập nhật driver NVIDIA |
| `CUDA out of memory` khi train | Chạy lại đúng lệnh: mạng đã train xong được giữ lại. Nếu vẫn lỗi, báo nhóm (có thể ép dữ liệu nằm trong RAM) |
| `No module named ...` | Chưa kích hoạt `.venv` hoặc chưa chạy bước 1 |
| `Zig not found` | `python -m pip install ziglang==0.13.0` |
| `Clock games: at most one job per physical core` | Giảm `--jobs` |
| `Configuration changed. Choose a fresh --out.` | Code hoặc bản build đã đổi giữa hai lần chạy, ví dụ sau `git pull`. Báo nhóm, đừng xóa ván cũ |
| Tải bị ngắt | Chạy lại đúng lệnh, nó tải tiếp từ chỗ dở |
| Báo hết RAM khi lọc | Thêm `--workers 6` vào lệnh `big` |
| Một bước báo `FAILED ... see research/team_jobs/logs/...` | Gửi file log đó cho nhóm |

## Ghi chú cho nhóm

- **Mốc so sánh:** E (`cellE_v2.bin`) với search null + LMR (cờ 24). Mốc này đã thắng search cũ +77 Elo. Mọi mạng mới dùng cùng search, cờ 24.
- **Mạng:** NNUE riêng của nhóm, (1.260 → H)×2 → B, SCReLU, ghép theo bên đi, lượng tử hóa int16. Loss tính trong không gian sigmoid, mũ 2,5. Nhãn = λ·kết quả ván + (1−λ)·q của MCTS px0. Luôn xuất epoch cuối, không chọn checkpoint theo validation.
- **Rủi ro chọn mạng:** chọn 1 trong 4 mạng dựa trên 60 ván lọc khá nhiễu, khoảng ±60 Elo. SPRT sau đó là một trận mới hoàn toàn, nên kết luận cuối không bị ảnh hưởng bởi việc chọn. Bảng lọc chỉ cho biết hướng: bucket, λ, độ rộng.
- **Đồng hồ:** máy này nhanh hay chậm khác máy gốc, nên chỉ so sánh trong cùng lần chạy.
- **Dữ liệu:** Kaggle `pikacat/px0data` (Pika Xiangqi Zero, Pikafish), giấy phép ODbL; ghi công trong báo cáo.
- **Chạy thử đường ống không cần đấu thật:** `run.py big --jobs 2 --dry-run THƯ_MỤC_SHARD_NHỎ` (50k thế, 1 epoch, ván giới hạn 2.000 nút).
