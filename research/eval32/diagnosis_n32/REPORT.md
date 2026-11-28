# Chẩn đoán N và N+32 — checkpoint giữ nguyên

## 1. Đúng run và kết quả theo cặp

Run: `runs\eval32-native-j4`. N là demo hiện tại; không train lại và không đổi evaluator demo. Checkpoint N+32: `7c67f09a557d5536d622cd147677ec3fe5d4dbd8df0bee843ff72b964e4be189`; trùng hash trọng số trong cấu hình đấu. Hash hai DLL native cũng khớp cấu hình. Bản pilot không được dùng. Các nước trong 100 ván N/N+32 đã được replay và kiểm tra hợp lệ; kết quả hết nước khớp màu bên thua.

Đồng hồ 10 giây/bên cho cả ván + 0.1 giây/nước, 4 job, giới hạn 160 lượt đơn. Đủ **50/50 cặp**, mỗi cặp cùng FEN, hai màu hoán đổi; không thiếu/trùng/sai màu.

| Góc nhìn | W/D/L | Score | Bootstrap score 95% | ΔElo | Bootstrap ΔElo 95% |
|---|---:|---:|---:|---:|---:|
| N | 51/24/25 | 63% | 56.0–70.0% | +92.5 | +41.9–+147.2 |
| N+32 | 25/24/51 | 37% | 30.0–44.0% | -92.5 | -147.2–-41.9 |

| Điểm N / hai ván | 0 | 0,5 | 1 | 1,5 | 2 |
|---|---:|---:|---:|---:|---:|
| Số cặp | 1 | 5 | 21 | 13 | 10 |

Bootstrap 50.000 lần, seed 3160, lấy lại cả cặp hai màu. Score và CI score khớp `summary.json`; ΔElo được tính từ score. Khoảng Hoeffding trong summary là phép đo khác, rộng hơn; không trộn với CI percentile bootstrap. Lý do kết thúc 100 ván: `{'move_limit': 11, 'no_legal_moves': 76, 'repetition': 13}`; không có thua hết giờ.

## 2. Tập đo và quy ước

Khóa danh sách `290` thế từ `99` ván nguồn trước khi chấm (holdout chỉ có 290, không tự bù thành 300). Seed 20261126; 7732 nước hợp lệ. Pilot 10 thế đã chấm đủ 318 nước; một nhóm có mate bị loại nguyên nhóm. Bộ đầy đủ giữ **254 thế**, **6915 nước**, loại `{'at_least_one_mate_child': 36}`. Chi tiết các nước mate và ID thế bị loại nằm trong `scores.json`; không lọc |cp| và không bỏ riêng nước xấu để nâng chỉ số.

Teacher: `['id name Pikafish 2026-09-06', 'id author the Pikafish developers (see AUTHORS file)']`, depth 8 ở mỗi thế con, Threads=1, Hash=16 MB, MultiPV=1, reset giữa các thế. CP teacher là phía bên đi ở con, đổi dấu đúng một lần về phía bên đi ở cha. Mate được lưu nguyên, không thay bằng cp giả. Độ sâu thực tế có trong SQLite. Hai kiểm tra ăn xe với đầy đủ quân cho Red/Black có điểm vật chất +910 cp; teacher ở phía cha lần lượt dương (+530/+549 cp). Thử ban đầu với tàn cuộc đã cho mate, được thay bằng control không mate và giữ bản ghi cũ trong cache, không tính vào thống kê.

Kiểm thử native: 318 nước / 10 cha, static khớp bản tham chiếu nguyên, quiescence N khớp Python N; max điểm các con khớp root depth 1 của DLL demo cho N/N-scale/N+32. Thư viện chẩn đoán riêng sao chép quiescence N, mỗi nước dùng cửa sổ đầy đủ [-200000,200000], ply=1, left=3; giữ lịch sử make/undo từ cha. Không dùng fail-high bound của cửa sổ hẹp để xếp hạng.

Top-1 là xác suất đúng nếu chọn đều trong các nước evaluator đồng hạng; mọi teacher argmax đều đúng. Regret = teacher max − trung bình teacher cp của tập evaluator argmax. Tau là Kendall tau-b, bỏ giá trị không xác định do cả nhóm đồng hạng chỉ ở chỉ số tau. Tính từng cha trước rồi lấy trung bình; CI delta bootstrap 10.000 lần theo toàn ván nguồn, seed 20261126.

## 3. Xếp hạng các nước cùng cha và giảm phần dư

Đọc train/export xác nhận target residual trên nền 0,625 × N. Trong engine: `trunc(5 * N_red / 8) + round_half_away_from_zero(λ * raw_residual_red)`, rồi nhân side. Nhân λ trước khi round residual; λ=0 khớp N-scale, λ=1 khớp blob N+32 đã đấu. Không nhân λ vào điểm đã làm tròn. λ=0,25/0,5 là thăm dò cùng bộ nhãn; nếu chọn λ ở đây phải đấu xác nhận bằng khai cuộc mới.

| Mức | Evaluator | Top-1 ↑ | Tau-b ↑ | Regret cp ↓ | n Top-1/regret | n tau |
|---|---|---:|---:|---:|---:|---:|
| static | N | 28.03% | 0.1592 | 117.43 | 254 | 252 |
| static | lambda0 | 27.76% | 0.1614 | 117.26 | 254 | 252 |
| static | lambda0.25 | 30.45% | 0.1899 | 109.18 | 254 | 254 |
| static | lambda0.5 | 26.57% | 0.1814 | 100.82 | 254 | 254 |
| static | N+32 | 22.83% | 0.1727 | 110.32 | 254 | 254 |
| quiescence | N | 36.68% | 0.3329 | 51.88 | 254 | 253 |
| quiescence | lambda0 | 36.35% | 0.3339 | 50.93 | 254 | 253 |
| quiescence | lambda0.25 | 37.01% | 0.3309 | 50.06 | 254 | 254 |
| quiescence | lambda0.5 | 32.28% | 0.3215 | 54.26 | 254 | 254 |
| quiescence | N+32 | 27.56% | 0.3016 | 61.34 | 254 | 254 |

| Mức | Delta N+32 − N | Giá trị | Bootstrap theo ván 95% | n / ván nguồn |
|---|---|---:|---:|---:|
| static | top1 | -5.197 điểm % | [-10.359; -0.039] | 254 / 99 |
| static | tau | +0.007 | [-0.018; +0.035] | 252 / 99 |
| static | regret | -7.115 cp | [-32.910; +17.720] | 254 / 99 |
| quiescence | top1 | -9.121 điểm % | [-14.584; -3.796] | 254 / 99 |
| quiescence | tau | -0.034 | [-0.054; -0.014] | 253 / 99 |
| quiescence | regret | +9.458 cp | [-2.200; +22.310] | 254 / 99 |

Đầy đủ delta và CI của mọi λ so với N nằm ở `metrics.json`; mọi kết luận λ là thăm dò.

## 4. Ba thế minh họa

Chọn có chủ đích: trường hợp N+32 mất regret nhiều nhất sau q, trường hợp cải thiện nhiều nhất sau q, và một trường hợp sai khác static lớn ở ván nguồn khác. Đây là minh họa cực trị, không phải tần suất đại diện. Bảng chỉ liệt kê nước đầu trong tập đồng hạng theo thứ tự sinh nước; cột tie ghi kích thước tập. Các chỉ số phía trên vẫn lấy kỳ vọng đều trên toàn tập đồng hạng. Các lựa chọn này ở mức static/q, không phải nước search sâu theo đồng hồ.

### N+32 tệ hơn sau q — ID 154, fresh-109

```text
2R6/8r/4k4/p1C3p2/2P6/P7p/r8/3AB4/9/4KA3 w - - 0 1
```

| Mức | Bản | Nước đại diện | Teacher cp phía cha | Regret nước đại diện cp | Tie |
|---|---|---|---:|---:|---:|
| static | N | a4a5 | -189 | 753 | 1 |
| static | N+32 | c9c7 | 564 | 0 | 1 |
| quiescence | N | c9c7 | 564 | 0 | 1 |
| quiescence | N+32 | c9g9 | -440 | 1004 | 1 |
| depth8 | Pikafish | c9c7 | 564 | 0 | 1 |

### N+32 tốt hơn sau q — ID 11, fresh-147

```text
2b1r4/r3ck3/1c7/2p1p1p1p/p8/6P2/P1P1P3P/4B4/4K1R2/RNB2A1N1 w - - 0 1
```

| Mức | Bản | Nước đại diện | Teacher cp phía cha | Regret nước đại diện cp | Tie |
|---|---|---|---:|---:|---:|
| static | N | g4g5 | -135 | 440 | 1 |
| static | N+32 | h0i2 | -218 | 523 | 1 |
| quiescence | N | h0f1 | -127 | 432 | 1 |
| quiescence | N+32 | b0c2 | 285 | 20 | 1 |
| depth8 | Pikafish | h0g2 | 305 | 0 | 1 |

### Sai khác static lớn — ID 204, fresh-87

```text
r1baka3/3C5/2n5b/p1p1p1prp/9/6P2/P1P1N3P/4B4/9/RNBAK3R w - - 0 1
```

| Mức | Bản | Nước đại diện | Teacher cp phía cha | Regret nước đại diện cp | Tie |
|---|---|---|---:|---:|---:|
| static | N | g4g5 | 461 | 117 | 1 |
| static | N+32 | i0h0 | -545 | 1123 | 1 |
| quiescence | N | b0c2 | 548 | 30 | 1 |
| quiescence | N+32 | d8d1 | 578 | 0 | 1 |
| depth8 | Pikafish | d8d1 | 578 | 0 | 1 |

## 5. Kết luận: số đo và giả thuyết

**Đã đo:** MAE/rho giữa các thế trên fresh holdout cũ là N: 425.48 cp / 0.8743; N-scale: 264.80 cp / 0.8743; augmented_matched_scaled_32: 203.70 cp / 0.9057. Đây là quan hệ giữa các thế khác nhau, không trực tiếp đo chọn nước trong cùng cha.
**Đã đo — bằng chứng xếp hạng rõ nhất:** sau quiescence, Top-1 giảm 9.12 điểm %, CI [-14.58; -3.80], tau-b giảm 0.0341, CI [-0.0541; -0.0136]. Cả hai CI không chứa 0. Đây là bằng chứng trên cùng các thế/nhãn rằng evaluator λ=1 sau q xếp nước kém hơn N, dù MAE giữa các thế tốt hơn.
**Đã đo — Static:** delta regret -7.11 cp [-32.91; +17.72]. Chưa tách được chiều khác biệt regret ở CI 95%.
**Đã đo — Sau quiescence:** delta regret +9.46 cp [-2.20; +22.31]. Chưa tách được chiều khác biệt regret ở CI 95%.
**Đã đo từ chính trận đấu:** N/N+32 lần lượt có độ sâu hoàn tất trung bình 5.571/5.495, NPS gộp 773824/737357; N+32 chậm hơn 4.7% theo NPS quan sát. Không có ván thua hết giờ. Các bot gặp thế khác nhau nên chênh lệch NPS/độ sâu này không phải hiệu ứng nhân quả đã kiểm soát.
**Thăm dò λ:** λ=0,25 sau q đạt 37.01% Top-1, regret 50.06 cp. So λ=1, delta Top-1 +9.45 điểm % [+5.20; +13.77], delta regret -11.28 cp [-18.69; -4.54]. Kết quả phù hợp giả thuyết residual quá mạnh đối với việc xếp nước sau q; chưa chứng minh damping tăng Elo. λ=0,25 chưa chứng minh tốt hơn N ở CI của ba chỉ số. Có nhiều so sánh λ hậu nghiệm, chưa hiệu chỉnh đa kiểm định; cần khai cuộc mới cho xác nhận.
**Giả thuyết cần tách:** residual học mục tiêu điểm thế có thể sai thứ hạng trong nhóm nước cùng cha; quiescence có thể sửa hoặc làm lộ thêm sai số; chi phí accumulator/evaluator và thay đổi cây ảnh hưởng độ sâu trong cùng đồng hồ. Các phép đo ở đây chẩn đoán từng phần, chưa chứng minh một nguyên nhân duy nhất gây 37%. Muốn quy trách nhiệm riêng cho tốc độ cần đối đầu/fixed-node hoặc fixed-depth có kiểm soát, không suy từ MAE hay một vài thế minh họa. Giữ N làm demo. Không retrain hoặc thay λ của engine thật trong lượt này.

## 6. Artifact và tái lập

Thư mục: `research/eval32/diagnosis_n32/`. `pairs.json` lưu đủ 50 cặp và hash từng ván; `parents.jsonl` là danh sách khóa trước nhãn; `teacher.json` + `teacher.sqlite` là metadata/cache từng con; `scores.json` lưu điểm mọi nước, loại mẫu và metric từng cha; `metrics.json` lưu mean/delta/CI/n; `native_tests.json` và `native/build.json` lưu kiểm thử/provenance; `examples.json` lưu đầy đủ ba nhóm nước.

```powershell
Set-Location 'C:\Users\PC\Documents\XiangqiLab_Elo'
python -B research/eval32/diagnose32.py pairs runs/eval32-native-j4
python -B -u research/eval32/diagnose_match.py all
python -B -u research/eval32/diagnose_report.py
```

Nếu bị ngắt, chạy lại cùng lệnh; cache SQLite commit từng thế con. Script khóa manifest, checkpoint và teacher để không trộn nhãn. Có thể chạy riêng `prepare`, `build`, `pilot`, `collect`, `score`, `aggregate`; `collect` đòi pilot đã đạt. Không sửa các DLL demo, checkpoint đã chọn hoặc kết quả trận đấu.
