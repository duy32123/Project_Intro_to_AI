# Việc 7 · Thử NNUE "theo vị trí tướng trong cung" (chỉ train, khoảng 20–30 phút)

Mạng hiện tại chỉ thấy "quân gì ở ô nào" (1.260 đặc trưng). Ý tưởng riêng cho cờ tướng: **tướng không bao giờ rời cung 3×3**, nên ta có thể cho mạng thấy thêm "quân gì ở ô nào, **khi tướng mình đứng ở ô nào trong cung**". Số đặc trưng chỉ là 9 × 1.260 = 11.340 (cờ vua cần 64 × 640 = 40.960 vì vua đi khắp bàn). Shard px0 của bạn **đã chứa sẵn** các id này, nên không cần chuyển đổi lại.

Việc này chỉ train 2 mạng giống hệt nhau, khác mỗi đặc trưng, rồi so sai số trên tập kiểm tra. **Không** đấu ván, **không** build engine.

## Lệnh

Như việc 3: thư mục gốc repo, `.venv` đã kích hoạt, shard px0 vẫn ở `research/nnue/data/px0/`. Code nằm trên nhánh `team-jobs` (nếu bạn còn ở nhánh `ket-qua-viec4` thì lệnh `checkout` dưới đây sẽ chuyển về).

```
git fetch origin
git checkout team-jobs
git pull origin team-jobs
python -B research/nnue/train_palace.py --features plain  --name palace_pilot_plain
python -B research/nnue/train_palace.py --features palace --name palace_pilot_palace
```

Mỗi lệnh train 10 epoch trên toàn bộ px0 (khoảng 33 triệu thế). Ở việc 3, mạng cùng cỡ mất 36–52 giây mỗi epoch, nên mỗi lệnh khoảng **8–12 phút**. Mạng `palace` có thể chậm hơn một chút. Hai lệnh phải chạy **nối tiếp**, không chạy song song (cùng dùng GPU).

Mỗi epoch in một dòng JSON. Chỉ số cần xem: `px0_val_mse_q` (càng nhỏ càng tốt), `ours_val_mse`, `static_regret` (càng nhỏ càng tốt), `static_top1` (càng lớn càng tốt).

Nếu báo hết bộ nhớ GPU: thêm `--store cpu` (dữ liệu để ở RAM, chậm hơn).

## Gửi kết quả lại

```
git checkout -b ket-qua-viec7
git add research/team_jobs/results/palace
git commit -m "Job 7: palace-king NNUE pilot"
git push -u origin ket-qua-viec7
```

**Không** thêm `research/nnue/runs/` (có file trọng số float khoảng 6 MB) và `research/nnue/data/`.

## Ghi chú kỹ thuật

- Hai mạng dùng cùng dữ liệu, seed, lịch learning rate (OneCycle 1e-3), loss (|sigmoid − mục tiêu|^2,5), λ 0,5, batch 16.384, lật trái phải, độ rộng 128, 1 bucket, như `x128b1_l50`.
- Mạng `palace` được "tách đôi": trọng số = W[quân-ô] + V[ô tướng, quân-ô], với V bắt đầu từ 0. Vì vậy ở bước 0 nó giống hệt mạng `plain`, và chỉ học thêm phần phụ thuộc vị trí tướng. Khi lật trái phải, cột của ô tướng trong cung cũng được lật.
- Chỉ số offline ở việc 3 không dự đoán được Elo. Nên đây là bằng chứng sơ bộ cho ý tưởng, chưa phải kết luận. Muốn đo Elo phải sửa thêm engine C (`xnet.h`): mỗi bên cần biết ô tướng của mình, và khi tướng đi thì tính lại accumulator của bên đó.
