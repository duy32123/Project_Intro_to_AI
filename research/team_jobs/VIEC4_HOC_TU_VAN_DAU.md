# Việc 4 · Học từ chính ván đấu của bot (chơi → Pikafish chấm → train tiếp → SPRT)

Bot mạnh nhất hiện tại là `x128b1_l50` + cờ 24. Việc này cho nó đánh với Fairy-Stockfish skill 20 và tự đấu, nhờ Pikafish chấm điểm **những thế cờ mà bot thật sự đi tới**, rồi train tiếp mạng trên px0 trộn thêm các thế đó. Mục đích là vá chỗ yếu "lệch phân phối": px0 là thế từ các ván tự đấu rất mạnh, còn bot của ta hay đi tới những thế khác.

Mọi lệnh chạy từ thư mục gốc của repo, trong `.venv` đã cài như việc 3. Mỗi bước đều chạy lại được: bị ngắt thì chạy lại đúng lệnh cũ, nó làm tiếp từ chỗ dở.

## Kết quả vòng 1 (đã chạy, 2026-11-30)

**Không có lợi.** dg1 với `x128b1_l50` (cờ 24): 139/113/148, **−8 Elo [−22; 6]**, LLR −2,71, hết 200 khai cuộc. Mạng đối chứng (train y hệt nhưng không có thế mới): 133/135/132, +1 [−13; 15]. Mạng có học được thế của chính nó (MSE trên các thế đó 0,0171 → 0,0159), nhưng không đổi thành Elo. Nhiều khả năng là vì ở độ sâu khoảng 9–10, search đã che phần lớn lỗi tĩnh nhỏ, và 125k thế chỉ chiếm khoảng 3% số mẫu khi train. Số liệu ở `research/team_jobs/results/dagger-r1/summary.json`.

## Lệnh

```
python -B research/team_jobs/run.py dagger --jobs 6
```

`--jobs` là số P-core (i7-13620H: 6). Lệnh này làm lần lượt:

| Bước | Việc | Thời gian ước tính (i7-13620H + RTX 5050) |
|---|---|---|
| 0 | Build và tự kiểm tra engine. Nếu chưa có shard px0 thì chuyển đổi từ `data.bin` (tải trước nếu chưa có) | 1 phút, hoặc thêm khoảng 30 phút để chuyển đổi |
| 1 | Chơi 3.000 ván, 20.000 nút mỗi nước: 60% với Fairy 20, 40% tự đấu | Khoảng 30 phút (đo: 28 ván trong 16 giây với 14 worker) |
| 2 | Pikafish chấm mọi thế không bị chiếu (depth 12, WDL): khoảng 60 thế mỗi ván, tổng khoảng 180 nghìn thế | Khoảng 35–40 phút (đo: khoảng 85 thế/giây với 14 luồng) |
| 3 | Đóng gói thành shard (bỏ thế mà nước tốt nhất là ăn quân, như px0) | 1–2 phút |
| 4 | Train tiếp 2 mạng từ `x128b1_l50`: `dg1` (4M thế px0 + 10% mỗi batch là thế mới) và `dg1_ctrl` (đối chứng: giống hệt nhưng không có thế mới) | Vài phút GPU |
| 5 | SPRT từng mạng với `x128b1_l50` ở 10 + 0,1 | 10–40 phút mỗi mạng |

Bước 1–3 dùng hết CPU (14 worker) nhưng không phụ thuộc thời gian, nên vẫn dùng máy nhẹ nhàng được. **Ở bước 5 (SPRT theo đồng hồ), không dùng máy cho việc nặng.**

Tổng cộng khoảng **2–2,5 giờ** nếu đã có shard px0, thêm khoảng 30 phút nếu phải chuyển đổi.

## Đọc kết quả

Cuối cùng có hai dòng, ví dụ (minh họa, không phải kết quả thật):

```
SPRT dg1 vs x128b1_l50: 70/60/50, +35 Elo [5, 66], H1 accepted (candidate gains)
SPRT dg1_ctrl vs x128b1_l50: 55/80/65, -17 Elo [-45, 10], H0 accepted (no gain)
```

| dg1 | dg1_ctrl | Kết luận |
|---|---|---|
| H1 | H0 | **Thế cờ mới có ích**: đúng điều cần chứng minh. Có thể làm vòng 2 (`--round 2`) |
| H1 | H1 | Có lợi, nhưng phần lớn là do train thêm px0, không phải do thế mới. So hai mức Elo để biết thế mới thêm được bao nhiêu |
| H0 | H0 | Thế mới chưa giúp gì. Thử thêm ván/thế, đổi `--extra-frac`, hoặc dừng ở đây |
| H0 | H1 | Thế mới làm hại (nhãn Pikafish khác thang px0, hoặc quá khớp). Không dùng |

`inconclusive` nghĩa là chưa đủ ván để kết luận.

Kết quả nằm ở `research/team_jobs/results/dagger-r1/` (`summary.json`, 2 mạng `.bin`, log train) và `runs/sprt-dg1-vs-x128b1/`, `runs/sprt-dg1_ctrl-vs-x128b1/`. Dữ liệu ván và nhãn (vài chục MB) nằm trong `research/nnue/data/dagger/r1/`, git bỏ qua.

## Tùy chọn

| Tùy chọn | Mặc định | Ý nghĩa |
|---|---|---|
| `--games` | 3.000 | Số ván để lấy thế |
| `--nodes` | 20.000 | Số nút mỗi nước khi chơi (bot ta và Fairy) |
| `--depth` | 12 | Độ sâu Pikafish khi chấm |
| `--extra-frac` | 0,1 | Tỉ lệ thế mới trong mỗi batch |
| `--positions` | 4.000.000 | Số thế px0 dùng khi train tiếp |
| `--epochs`, `--lr` | 2; 0,0002 | Train tiếp ngắn, learning rate thấp để không quên px0 |
| `--no-control` | tắt | Bỏ mạng đối chứng (nhanh hơn, nhưng không biết lợi đến từ đâu) |
| `--round` | 1 | Vòng thứ mấy; mỗi vòng có thư mục và tên mạng riêng |
| `--dry-run THƯ_MỤC_SHARD_NHỎ` | | Chạy thử cả chuỗi với dữ liệu tí hon, không đánh ván theo đồng hồ |

## Ghi chú kỹ thuật

- **Nhãn:** q = (W + D/2) / 1000 từ WDL của Pikafish, theo bên đi; cùng thang [0; 1] với q của px0. Mặc định nhãn thế mới chỉ dùng Pikafish (`--extra-lam 0` trong `train_px0.py`), không dùng kết quả ván của bot.
- **WDL của Pikafish rất dứt khoát:** khi chạy thử, khoảng 94% số thế có q dưới 0,1 hoặc trên 0,9. Mạng sẽ được kéo về phía "thắng/thua rõ" ở các thế đó. Đây là một lý do cần mạng đối chứng.
- **Lượng tử hóa:** mạng xuất ra lệch mạng float trung bình khoảng 10–20 cp ở các thế có điểm lớn (hàng nghìn cp). Đó là do làm tròn trọng số int16, có ở mọi mạng, không phải do train tiếp. Riêng đường tính số nguyên chỉ lệch khoảng 0,5 cp.
- Đã chạy khô cả chuỗi trên máy gốc: chơi, chấm, đóng gói, train cả 2 mạng (khớp bit-exact), SPRT, chạy tiếp.
