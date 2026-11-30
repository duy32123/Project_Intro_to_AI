# Việc 5 · Gói cải tiến search: thử từng kỹ thuật bằng SPRT

Bot mạnh nhất hiện tại là mạng `x128b1_l50` + search cờ 24 (null move + LMR). Việc này thử **4 kỹ thuật search mới**, mỗi kỹ thuật một cờ, và đo từng cái bằng SPRT với cờ 24 (cùng mạng). Các kỹ thuật đạt (H1) sau đó được gộp lại và SPRT thêm một lần.

| Tên | Cờ | Ý tưởng |
|---|---|---|
| `checkext` | 24 + 128 = 152 | Bên đi đang bị chiếu thì search sâu thêm 1 ply |
| `rfp` | 24 + 256 = 280 | Reverse futility: ở độ sâu ≤ 6, nếu điểm tĩnh trừ 120 × độ sâu vẫn ≥ beta thì cắt nhánh (chỉ ở nút không phải PV, không bị chiếu) |
| `asp` | 24 + 512 = 536 | Aspiration: từ độ sâu 4, search gốc với cửa sổ ±40 quanh điểm lần trước, trượt thì nới dần |
| `tm` | 24 + 1.024 = 1.048 | Quản lý thời gian: không bắt đầu lần lặp mới sau 0,7 × ngân sách; lần lặp đang chạy được kéo tới 2,5 × ngân sách (tối đa 40% thời gian còn lại) |

## Kết quả (đã chạy, 2026-11-30)

Máy Windows, 6 job. Chỉ `tm` đạt H1 (**+45 Elo**), nên không chạy SPRT tổ hợp. Các bước tiếp theo nâng mốc lên **cờ 1304** (`tm` + `rfp`, +32 Elo so với 1048). Biên RFP 80 và 160 đều kém 120. Hai kiểu check extension nhẹ (cờ 2048, 4096) không có lợi. Bảng đầy đủ ở `research/search/README.md`.

## Lệnh

Như việc 3: thư mục gốc repo, `.venv` đã kích hoạt, `git pull` để có code mới nhất.

```
git pull
python -B research/team_jobs/run.py search --jobs 8
```

`--jobs` = số P-core như việc 3. Lệnh này build lại engine (code search đã đổi), tự kiểm tra (chữ ký bench của cờ 24 và 88 không đổi), rồi chạy 4 SPRT lần lượt, mỗi SPRT tối đa 400 ván. Ước tính **10–40 phút mỗi SPRT, tổng 1–3 giờ**. Trong suốt thời gian này **không dùng máy cho việc nặng**.

Chỉ chạy một vài kỹ thuật: `--only checkext,rfp`. Bỏ SPRT tổ hợp: `--no-combo`. Bị ngắt thì chạy lại đúng lệnh cũ, nó làm tiếp.

## Đọc kết quả

Sau mỗi SPRT có một dòng, ví dụ (minh họa, không phải kết quả thật):

```
SPRT rfp (flags 280) vs flags 24: 80/70/50, +52 Elo [20, 85], H1 accepted (candidate gains)
```

- `H1 accepted`: kỹ thuật đó làm bot mạnh hơn, giữ lại.
- `H0 accepted`: không mạnh hơn (có thể còn yếu đi, như cờ 88 trước đây), bỏ.
- `inconclusive`: chưa đủ ván để kết luận.

Nếu có từ 2 kỹ thuật đạt H1, cuối cùng có thêm dòng `SPRT combo (...)` cho bản gộp.

## Gửi kết quả

```
git checkout -b ket-qua-viec5
git add research/team_jobs/results/search research/team_jobs/logs runs/sprt-*-vs-f24 research/search/results/progress.log
git commit -m "Job 5: search package SPRT results"
git push -u origin ket-qua-viec5
```

## Ghi chú kỹ thuật

- Khi tắt các cờ mới, search giữ nguyên từng nút. Đã kiểm tra trên máy gốc: cờ 0 khớp `tree.dll` gốc, cờ 24 và 88 khớp chữ ký tham chiếu.
- Bench ở độ sâu 8 với mạng `x128b1_l50`, so với cờ 24: `checkext` tăng 54% số nút (search sâu hơn ở các nhánh chiếu), `rfp` giảm 48%, `asp` tăng 4%, `tm` không đổi (nó chỉ tác dụng khi chơi theo đồng hồ).
- Thử 4 ván theo đồng hồ với `tm`: tổng thời gian dùng ngang bản thường, có nước được nghĩ lâu hơn, không ván nào hết giờ.
- Biên RFP (120 × độ sâu) và cửa sổ aspiration (±40) là giá trị mặc định, **chưa tinh chỉnh**. Nếu `rfp` hoặc `asp` ra H0, có thể là do tham số chứ không hẳn do kỹ thuật.
