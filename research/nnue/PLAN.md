# Kế hoạch: bot mạnh hơn E bằng search mới và NNUE riêng (2026-11-28)

Mục tiêu: bot mạnh hơn E (mạng w32 + search cũ) khi đấu thật ở 10+0,1, đo bằng SPRT. Mọi đợt train lớn chỉ chạy khi người phụ trách quyết định, sau khi các thí nghiệm nhỏ dưới đây cho kết quả rõ.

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
| C (chuẩn bị) | `convert_px0.py` nhanh gấp khoảng 3,5 lần (worker trả mảng numpy, hàng đợi nối tiếp), output giống hệt từng byte trên 5.000 ván. Thử 5.000 ván: 407.089 thế train và 8.578 thế val, khoảng 81 thế giữ lại mỗi ván. Ước tính khoảng 438k ván, khoảng 34M thế, shard khoảng 5,1 GB. Giao chạy cùng SPRT cờ 88 với 24 qua `research/team_jobs` |
| D (chuẩn bị) | `train_px0.py` viết xong và kiểm tra hết chuỗi: train → lượng tử hóa (sai số trung bình 4–5 cp, tối đa khoảng 25 cp so với float) → engine C khớp bit-exact (1 và 8 bucket) → đấu được trong `xmatch`. Mạng 128 trên 1,05M nhãn của ta, 8 epoch: khoảng 2 s/epoch GPU, đánh giá vật chất hợp lý (Đen thiếu xe: +658/−579). Chỉ là thử nghiệm đường ống, **chưa** phải thí nghiệm D: regret tĩnh đo trên 425 thế cha nên rất nhiễu. Thí nghiệm D thật chờ shard px0 và quyết định |
| F (đã quyết, 2026-11-28) | Người phụ trách chọn đi thẳng lên train lớn, giao cho bạn thứ hai trong nhóm: `research/team_jobs/run.py big`. 4 mạng (128 b1 λ 0,5; 128 b8 λ 0,5; 128 b8 λ 0,25; 256 b8 λ 0,5), toàn bộ px0, 10 epoch, epoch cuối. Mỗi mạng lọc bằng 30 cặp ván 10+0,1 với E + cờ 24, mạng tốt nhất vào SPRT [0; 10]. Đã chạy khô toàn bộ đường ống (train, kiểm tra bit-exact cả bản 256, lọc, SPRT, chạy tiếp). Rủi ro đã biết: bỏ qua bước D nên nếu thua E sẽ khó biết vì sao; mạng thuần không có N làm residual như E |

## 5. Điều kiện để đi tiếp lên train lớn

- Mạng 128 ở bước D thắng E trong SPRT ([0, 10], α = β = 0,05) khi dùng cùng search null + LMR.
- Đường cong ở bước E vẫn đi lên từ 4M tới 16M (validation loss trên px0 và trên tập của ta, cùng SPRT).
- nps của mạng mới không thấp hơn E quá 40%, hoặc đã có phương án SIMD.

Không đạt điều kiện nào thì dừng lại phân tích, không train lớn.
