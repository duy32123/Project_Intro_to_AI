# Kế hoạch: bot mạnh hơn E bằng search mới và NNUE riêng (2026-11-28)

Mục tiêu: bot mạnh hơn E (mạng w32 + search cũ) khi đấu thật ở 10+0,1, đo bằng SPRT. Mọi đợt train lớn chỉ chạy khi người phụ trách quyết định, sau khi các thí nghiệm nhỏ dưới đây cho kết quả rõ.

> **Trạng thái (2026-11-29): mục tiêu đã đạt.** Search null + LMR: **+77 Elo** so với search cũ (cùng mạng E). NNUE riêng train trên px0 (`x128b1_l50`): **+83 Elo [53; 114]** so với E khi cùng search null + LMR, SPRT chấp nhận H1. Bot mạnh nhất hiện tại: **`x128b1_l50` + cờ 24**. Bước D và E bị bỏ qua theo quyết định của người phụ trách (xem dòng F và mục 6).

## 1. Những gì đã biết

| Chủ đề | Bằng chứng | Độ tin cậy |
| --- | --- | --- |
| Search null + LMR | Cùng 0,2 s/nước: sâu 9,1 ply thay vì 5,75; chọn nước tốt hơn 10,8 cp [1,8; 24,3] trên holdout. Ở 1 s: không phân biệt được | Trung bình; chưa đấu ván nào |
| Ghép theo bên đi (stm) tốt hơn "Đỏ trừ Đen" | Offline trên 1M thế: MAE 120 → 114, regret 94 → 86 | Thấp–trung bình (1 seed, offline) |
| Đặc trưng cung tướng cần factoriser | Không phân tách: MAE tệ hơn; có phân tách: tốt nhất nhóm nhỏ. Khớp tài liệu | Trung bình |
| Mạng lớn hơn, nhiều lớp | MAE giảm nhưng regret không rõ; tài liệu cảnh báo chậm ở 10+0,1 | Thấp |
| Chỉ số offline dự đoán Elo kém | Báo cáo trước: C ngang N offline nhưng +85 Elo trong arena | Cao |
| Dữ liệu là yếu tố lớn nhất | Thí nghiệm A–E và mọi nguồn tham khảo | Cao |
| Dữ liệu px0 | Bộ giải mã khớp 35.960/35.960 nước; ước tính khoảng 33M thế sau lọc, có kết quả ván và Q của MCTS | Cao |

## 2. Các câu hỏi phải trả lời trước khi train lớn

1. **Riêng search null + LMR đáng bao nhiêu Elo?** Không cần train. Nó cũng là mốc so sánh cho mọi mạng mới.
2. **Dữ liệu px0 có tốt hơn nhãn Pikafish depth 8 của ta không, khi cùng số lượng?** Rủi ro: px0 là thế từ ván tự đấu rất mạnh, còn bot của ta gặp những thế "xấu" hơn (lệch phân phối).
3. **Mục tiêu train nên trộn thế nào giữa Q của search và kết quả ván** (λ = 0; 0,5; 0,75)?
4. **Đường cong theo lượng dữ liệu (1M → 4M → 16M) còn đi lên không?** Nếu đã bão hòa ở 4M thì train lớn 33M vô ích.
5. **Chi phí tốc độ:** mạng 128 SCReLU viết C thuần chậm hơn E bao nhiêu nps? Có cần SIMD không?
6. **Các bước kiến trúc (sau khi 1–5 rõ):** width 256/512, output bucket, bucket tướng + factoriser, mỗi bước một lần SPRT.

## 3. Rủi ro và cách chặn

| Rủi ro | Hậu quả | Cách chặn |
| --- | --- | --- |
| Native khác Python (dấu, góc nhìn, lượng tử hóa) | Mạng tốt mà bot đánh tệ | So khớp bit-exact trên hàng nghìn thế và đường đi push/pop, như đã làm cho w64 |
| Tràn int16 accumulator | Đánh giá sai ngẫu nhiên | Kẹp trọng số ±1,98 khi train; kiểm tra trường hợp tệ nhất (32 quân × 505 + bias < 32767) |
| Lệch phân phối thế (px0 so với ván của ta) | Mạng sai ở thế lạ | Câu hỏi 2: đo trực tiếp bằng SPRT, kèm loss trên tập validation của ta |
| Nhãn px0 nhiễu (Q của MCTS và kết quả ván) | Học kém | Câu hỏi 3 |
| Chỉ số offline đánh lừa | Chọn nhầm cấu hình | Mọi quyết định cuối bằng SPRT trong engine |
| Một seed may mắn | Kết luận sai | Kết luận chính dùng 2–3 seed |
| Giấy phép dữ liệu | Thiếu ghi công | README Pikafish ghi px0data là ODbL (Kaggle ghi "Unknown"). Ghi công rõ trong báo cáo, không phát hành lại dữ liệu |

## 4. Thứ tự làm và chi phí ước tính

| Bước | Việc | Chi phí | Cần quyết định? |
| --- | --- | --- | --- |
| A | Hạ tầng: native XNET + kiểm tra khớp, trình chạy SPRT, sửa LMR ở nút PV | Viết code, vài giờ | Không |
| B | SPRT: search null + LMR với search cũ (cùng mạng E) | 20–60 phút CPU | Không |
| C | Chuyển đổi toàn bộ px0 thành shard | 30–40 phút CPU (sau khi tối ưu) | **Có** (đã quyết: giao máy khác, `research/team_jobs`) |
| D | Thí nghiệm nhỏ: mạng (1.260 → 128)×2 → 1 trên 1M px0 so với 1M nhãn của ta; λ ∈ {0; 0,5; 0,75} trên 4M | Vài phút GPU mỗi lần; 3–4 lượt SPRT | **Có** |
| E | Đường cong dữ liệu 1M/4M/16M với công thức tốt nhất | Khoảng 1 giờ GPU; 1–2 SPRT | **Có** |
| F | Train lớn (toàn bộ 33M, có thể rộng hơn hoặc thêm bucket) | Khoảng 1–3 giờ GPU | **Có**, chỉ khi D–E đạt điều kiện dưới |

## Kết quả đã có

| Bước | Kết quả |
| --- | --- |
| A | Native XNET (1.260 → 128)×2 → 1 SCReLU khớp bit-exact với Python (9.168 lần đánh giá, cả push lẫn pop). Chậm hơn E khoảng 11% (1,22M so với 1,38M nps). Search cũ vẫn cho đúng chữ ký bench. SPRT trong `research/search/xmatch.py` (`--sprt 0 10`, tối thiểu 10 cặp, khai cuộc AB) |
| B | Null + LMR (cờ 24) với search cũ, cùng mạng E, 10+0,1, 6 job: **+77 Elo [46; 109]**, 71/43/38 trên 152 ván; SPRT chấp nhận H1 sau 76 cặp. Độ sâu trung bình 8,4 so với 5,5. Kết quả ở `runs/sprt-E-nullLMR-vs-base`. Từ giờ mốc so sánh là **E + cờ 24** |
| C | **Đã chạy** (máy Mac chip Apple 5,7 phút; máy Windows thứ hai 8 phút; số liệu giống hệt): 400.039 ván → **32.830.804 thế train** (17 shard) + 671.375 thế val; 12.375 ván không còn thế nào sau lọc. `research/team_jobs/results/px0_manifest.json` (nhánh `ket-qua-team-jobs`) |
| C (chuẩn bị) | `convert_px0.py` nhanh gấp khoảng 3,5 lần (worker trả mảng numpy, hàng đợi nối tiếp), output giống hệt từng byte trên 5.000 ván. Thử 5.000 ván: 407.089 thế train và 8.578 thế val, khoảng 81 thế giữ lại mỗi ván. Ước tính khoảng 438k ván, khoảng 34M thế, shard khoảng 5,1 GB. Giao chạy cùng SPRT cờ 88 với 24 qua `research/team_jobs` |
| D (chuẩn bị) | `train_px0.py` viết xong và kiểm tra hết chuỗi: train → lượng tử hóa (sai số trung bình 4–5 cp, tối đa khoảng 25 cp so với float) → engine C khớp bit-exact (1 và 8 bucket) → đấu được trong `xmatch`. Mạng 128 trên 1,05M nhãn của ta, 8 epoch: khoảng 2 s/epoch GPU, đánh giá vật chất hợp lý (Đen thiếu xe: +658/−579). Chỉ là thử nghiệm đường ống, **chưa** phải thí nghiệm D: regret tĩnh đo trên 425 thế cha nên rất nhiễu. Thí nghiệm D thật chờ shard px0 và quyết định |
| F (đã quyết, 2026-11-28) | Người phụ trách chọn đi thẳng lên train lớn, giao cho bạn thứ hai trong nhóm: `research/team_jobs/run.py big`. 4 mạng (128 b1 λ 0,5; 128 b8 λ 0,5; 128 b8 λ 0,25; 256 b8 λ 0,5), toàn bộ px0, 10 epoch, epoch cuối. Mỗi mạng lọc bằng 30 cặp ván 10+0,1 với E + cờ 24, mạng tốt nhất vào SPRT [0; 10]. Đã chạy khô toàn bộ đường ống (train, kiểm tra bit-exact cả bản 256, lọc, SPRT, chạy tiếp). Rủi ro đã biết: bỏ qua bước D nên nếu thua E sẽ khó biết vì sao; mạng thuần không có N làm residual như E |
| Cờ 88 | SPRT cờ 88 (24 + không giảm LMR ở nút PV) với cờ 24, mạng E, máy Mac 6 job: 82/68/96, **−20 Elo [−38; −1]**, chấp nhận H0 (LLR vượt −2,94 ở cặp 118; 5 cặp đang đánh dở cộng thêm sau đó). Độ sâu 8,8 so với 10,3: không giảm ở PV làm mất khoảng 1,5 ply. **Giữ cờ 24.** `runs/sprt-E-nopv-vs-nullLMR` (nhánh `ket-qua-team-jobs`) |
| F | **Đã chạy** (Windows, Intel 20 luồng, GPU NVIDIA, 8 job). Mỗi mạng train 6–9 phút (36–52 s/epoch, dữ liệu nằm trên GPU). Lọc 30 cặp mỗi mạng với E + cờ 24 (bảng ở mục 6). **SPRT `x128b1_l50` với E + cờ 24: 60/28/32, +83 Elo [53; 114], chấp nhận H1 sau 60 cặp.** Độ sâu 9,28 so với 9,29; nps 1,13M so với 1,18M (chậm hơn E khoảng 4%). Mạng: `research/team_jobs/results/big/x128b1_l50.bin` (nhánh `ket-qua-viec3`), đã kiểm tra lại bit-exact trên máy gốc. Từ giờ mốc so sánh là **`x128b1_l50` + cờ 24** |
| Việc 5 (search) | Máy Windows, 6 job, mạng `x128b1_l50`, mỗi kỹ thuật so với cờ 24, khai cuộc A + B: **quản lý thời gian (cờ 1048) +45 Elo [19; 71], H1**; RFP (280) +16 [1; 30], check extension (152) +5, aspiration (536) +3, cả ba chưa kết luận. `runs/sprt-{tm,rfp,checkext,asp}-vs-f24`, `research/team_jobs/results/search/` |
| Cờ 1304 | RFP trên nền mốc mới: 1304 (= 1048 + RFP) với 1048, khai cuộc A + B + C (bộ C mới, `research/search/openings_c.py`, tối đa 500 cặp): 136/93/105, **+32 Elo [15; 50], H1** sau 167 cặp; độ sâu 8,23 so với 7,44. `runs/sprt-f1304-vs-f1048` |
| Biên RFP | Biên giờ chỉnh được lúc chạy (`xmatch` `FLAGS@BIÊN`). So với 120: biên 80 **−21 [−40; −4], H0**; biên 160 **−8 [−21; 5], H0**. **Giữ 120.** `runs/sprt-f1304m{80,160}-vs-f1304` |
| Check extension nhẹ | Không mở rộng ở chân trời, mỗi đường đi ít hơn độ sâu gốc / 2 lần. Cờ 5400 (= 1304 + 4096, chỉ khi d ≥ 3): **−4 [−15; 6], H0**. Cờ 3352 (= 1304 + 2048, chỉ nút PV): 144/109/144 sau 198 cặp, ±0 Elo, LLR −1,07, **bị ngắt** (máy hết pin), chưa kết luận. Ở khoảng 8 ply, độ sâu mất đi thiệt hơn phần nhìn thêm nước chiếu. **Không dùng** |
| Việc 4 (DAgger vòng 1) | Bạn thứ hai, máy Windows (1,38M nps, độ sâu khoảng 9,7). 3.000 ván ở 20k nút (1.741 với Fairy 20, bot được 48%; 1.259 tự đấu) → 163k thế Pikafish độ sâu 12 → 125k thế train, chiếm 10% mỗi batch, 4M thế px0, 2 epoch, lr 2e-4. **dg1: 139/113/148, −8 [−22; 6]**, LLR −2,71 (hết 200 khai cuộc); **đối chứng không có thế mới: +1 [−13; 15]**. Mạng có học thế của chính nó (MSE trên thế đó 0,0171 → 0,0159) nhưng không ra Elo. **Giữ `x128b1_l50`.** `research/team_jobs/results/dagger-r1/` |

| Bộ sinh nước nhanh | `engine/native/xmovegen.h`: cùng nước, cùng thứ tự (search khớp từng nút), nhanh ×2,1. Cờ 1304 bản nhanh với bản cũ: 78/50/50, **+55 Elo [31; 82], H1** sau 89 cặp; độ sâu 11,2 so với 10,2. `runs/sprt-fastgen-vs-oldgen-f1304` |

**Mốc hiện tại (2026-11-30): `x128b1_l50` + cờ 9496** (null + LMR + quản lý thời gian + RFP biên 120 + LMP), **với bộ sinh nước nhanh**. LMP +11 so với 1304; thêm futility không có lợi (+1 [−8; 9]).

## 5. Điều kiện để đi tiếp lên train lớn

- Mạng 128 ở bước D thắng E trong SPRT ([0, 10], α = β = 0,05) khi dùng cùng search null + LMR.
- Đường cong ở bước E vẫn đi lên từ 4M tới 16M (validation loss trên px0 và trên tập của ta, cùng SPRT).
- nps của mạng mới không thấp hơn E quá 40%, hoặc đã có phương án SIMD.

Không đạt điều kiện nào thì dừng lại phân tích, không train lớn.

Thực tế: người phụ trách quyết định đi thẳng lên F, không chờ D và E. Điều kiện về nps đạt (chậm hơn E 4%). Điều kiện "thắng E" đạt ngay ở bước F.

## 6. Thí nghiệm lớn (F): chi tiết

Bốn mạng, toàn bộ 32,8M thế px0, 10 epoch, lấy epoch cuối, 1 seed. Lọc: 30 cặp khai cuộc (60 ván) mỗi mạng với E + cờ 24, 10+0,1.

| Mạng | Rộng | Bucket | λ | Lọc: W/D/L | Lọc: Elo | px0 val MSE (q / kết quả) | Val của ta: MSE / regret cp | Sai số lượng tử hóa: TB / max cp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **x128b1_l50** | 128 | 1 | 0,5 | 27/12/21 | +35 [0; 76] | 0,0156 / 0,0591 | 0,0185 / 103,2 | 9,3 / 48 |
| x128b8_l50 | 128 | 8 | 0,5 | 23/14/23 | 0 [−41; 47] | 0,0147 / 0,0581 | 0,0184 / 84,7 | 8,7 / 43 |
| x128b8_l25 | 128 | 8 | 0,25 | 24/16/20 | +23 [−6; 53] | 0,0143 / 0,0579 | 0,0187 / 83,7 | 8,1 / 49 |
| x256b8_l50 | 256 | 8 | 0,5 | 26/14/20 | +35 [6; 70] | 0,0143 / 0,0578 | 0,0183 / 90,9 | 7,0 / 30 |

Đọc kết quả:

- Cả bốn mạng ngang hoặc hơn E, nhưng chênh lệch giữa chúng nằm trong sai số của 60 ván. **Chưa kết luận được** về 8 bucket, λ hay độ rộng 256. `x128b1_l50` được chọn vì hòa điểm lọc với bản 256 và đứng trước trong danh sách. SPRT đánh toàn bộ ván mới, nên kết luận +83 không bị ảnh hưởng bởi việc chọn.
- Chỉ số offline lại không dự đoán được Elo: mạng thắng có px0 MSE và regret tệ nhất trong bốn mạng. Trong lúc train, MSE trên tập val của ta còn tăng nhẹ (0,016 → 0,019).
- Sai số lượng tử hóa (TB 7–9 cp, tối đa 30–50 cp) lớn hơn lúc thử với dữ liệu nhỏ, vì trọng số lớn hơn sau khi train lâu.
- Mạng định giá quân hợp lý: thiếu xe khoảng 1.100–1.200 cp, thiếu pháo khoảng 550–670 cp, thiếu mã khoảng 200–335 cp.
- Hạn chế: 1 seed mỗi mạng. Máy chạy có 20 luồng (nhiều khả năng 6 P-core + 8 E-core) với 8 job, nên có thể 2 job chạy trên E-core: kết quả nhiễu hơn nhưng không thiên vị bên nào, vì mỗi khai cuộc đánh cả hai màu.

## 7. Việc tiếp theo (chưa làm, chờ quyết định)

Cập nhật 2026-11-30: mốc là `x128b1_l50` + cờ 1304. Các mục cũ dưới đây vẫn còn; mục 2 nên đấu với cờ 1304 thay cho cờ 24.

1. Xác nhận +83 Elo trên máy khác (ví dụ máy Mac, 6 job).
2. Đấu `x128b1_l50` + cờ 24 với N (search và đánh giá viết tay) để trả lời câu hỏi của đề tài, rồi cập nhật báo cáo.
3. So sánh các biến thể bằng nhiều ván hơn (bucket, λ, độ rộng 256), hoặc thêm seed.
