# Tổng hợp kết quả thực nghiệm và hành trình phát triển bot (26/11 – 30/11/2026)

Tài liệu này gom toàn bộ kết quả từ các thư mục thí nghiệm vào một chỗ, theo thứ tự thời gian. Số liệu gốc nằm trong các README được dẫn ở từng mục và trong `runs/`.

## 0. Tóm tắt

**Bot chốt:** mạng NNUE `x128b1_l50` (train trên 32,8 triệu thế px0) + search alpha–beta viết bằng C với cờ **9496** (null move, LMR, quản lý thời gian, RFP, LMP) + bộ sinh nước nhanh dựa trên hình học cờ tướng.

| Câu hỏi | Trả lời |
|---|---|
| Mạng nơ-ron có thay được hàm đánh giá viết tay không? | Có. Cùng search, mạng E hơn N **+96 Elo** (10+0,1) và **+131 Elo** (depth 5) |
| Cái gì quan trọng nhất cho mạng? | **Dữ liệu.** Tăng từ 15 nghìn lên 1 triệu thế: +35 → +131 Elo (depth 5). Tăng độ rộng 32 → 64: không giúp |
| Search hiện đại đáng bao nhiêu? | Null + LMR +77; quản lý thời gian +45; RFP +32; bộ sinh nước nhanh +55; LMP +11 (mỗi số so với bản ngay trước) |
| NNUE riêng trên dữ liệu lớn? | `x128b1_l50` hơn E **+83 Elo [53; 114]** khi cùng search |
| Bot chốt mạnh cỡ nào so với engine ngoài? | **Thắng Fairy-Stockfish 14 ở mức mạnh nhất** (skill 20): 46/21/33, +45 [17; 74]. **Ngang Pikafish giới hạn độ sâu 7–9** |
| Còn kém Pikafish đầy đủ ở đâu? | Chủ yếu ở search: cần nhiều hơn khoảng 100 lần số nút để đạt cùng chất lượng nước đi. Sau đó là mạng nhỏ hơn khoảng 150 lần và ít dữ liệu hơn |

## 1. Phương pháp đo

- **Đấu theo cặp khai cuộc:** mỗi khai cuộc đánh hai ván, mỗi bên cầm Đỏ một lần. Khoảng tin cậy 95% bootstrap trên cả cặp (50.000 lần lấy mẫu lại).
- **Bộ khai cuộc:** A, B (từ các thí nghiệm trước), C (`research/search/openings_c.py`); từ cờ 1304 trở đi dùng A + B + C, tối đa 500 cặp.
- **Đồng hồ:** 10 giây mỗi bên cho cả ván + 0,1 giây mỗi nước (gọi tắt "10+0,1"). Một số trận dùng độ sâu cố định 5 để không phụ thuộc tốc độ máy.
- **SPRT** [0; 10] Elo, α = β = 0,05: dừng khi đủ bằng chứng là có lợi ít nhất 10 Elo (H1) hoặc không có lợi (H0). Thực thi trong `research/search/xmatch.py`.
- **Kiểm tra search không bị đổi ngoài ý muốn:** chữ ký bench (băm số nút, nước, điểm trên một tập thế cố định). Cờ 24 cho `ae6c70cb72c5a3fe` với 1.897.748 nút, cờ 88 cho `08aeba7cc4e97101` với 4.988.222 nút, khớp trên Windows x64 và macOS ARM.
- **Mạng native khớp bit-exact với Python:** 9.168 lần đánh giá dọc đường đi/hoàn tác.
- **Lưu ý:**
  - Kết quả theo đồng hồ chỉ so được trong cùng một lần chạy, vì tốc độ máy thay đổi theo ngày (1,34M nps ngày 27/11, khoảng 370k nps trong các trận `final-*`).
  - Các số Elo ở các mục sau đo nối tiếp, mỗi trận so với bản ngay trước và có khi trên máy khác, nên không cộng thẳng.
  - Chỉ số offline (MAE, regret) dự đoán Elo kém. Điều này lặp lại ở mục 3, 6 và 9, nên mọi quyết định cuối cùng đều dựa trên đấu thật.

## 2. Giai đoạn 1: bot N và hạ tầng

- **Bot N:** luật cờ tướng 10×9; search C gồm PVS, quiescence, bảng chuyển vị, sắp xếp nước, quản lý thời gian; hàm đánh giá viết tay; giao thức UCI; bàn cờ trên trình duyệt.
- **Sắp xếp nước học từ Pikafish** (`research/move_ordering`): dựng xong hạ tầng train, benchmark và giao diện; chỉ có lần chạy mẫu.
- **Dữ liệu ban đầu:** corpus 26 nghìn thế, nhãn Pikafish (bestmove ở depth 12, điểm ở depth 8).

## 3. Giai đoạn 2: đưa mạng nhỏ vào search (lần đầu thất bại)

| Thí nghiệm | Kết quả |
|---|---|
| Mạng residual 32 chiều, offline (`eval_pilot`) | MAE 202 cp so với 234 cp của bảng vị trí tuyến tính: tốt hơn |
| Đưa mạng đó (V1) vào search của N (`eval32`) | **−92,5 Elo**. Sau quiescence, mạng xếp các nước anh em kém hơn N |

Bài học: chỉ số offline tốt hơn không đảm bảo đấu thật tốt hơn.

## 4. Giai đoạn 3: hàm đánh giá viết tay so với mạng nơ-ron (báo cáo chính)

Search của N giữ nguyên. Mạng = 5/8 × N + residual (1 lớp ẩn trên 1.260 đặc trưng quân–ô), nhãn Pikafish depth 8, 3 seed mỗi ô. Mỗi bot đấu N trên 100 cặp khai cuộc. Chi tiết: `research/distill/README.md`.

| Bot | Độ rộng | Dữ liệu | Depth 5 | 10+0,1 |
|---|---|---|---|---|
| A | 32 | 14.662 thế | +35 [−2; +72] | −3 [−38; +31] |
| B | 64 | 14.662 | +38 [+9; +69] | +12 [−16; +40] |
| C | 32 | 103.485 | +85 [+54; +117] | +81 [+49; +117] |
| D | 64 | 103.485 | +74 [+40; +109] | +65 [+37; +96] |
| **E** | **32** | **1.052.946** | **+131 [+98; +166]** | **+96 [+69; +127]** |
| NE | bảng vị trí tuyến tính (ridge) | | | −72 [−104; −40] |

So với Fairy-Stockfish skill 5 (10+0,1): N +10 [−19; +40], **E +158 [+119; +200]**.

Kết luận: dữ liệu là yếu tố lớn nhất; độ rộng 64 không hơn 32; holdout offline gần như không phân biệt được các bot.

## 5. Giai đoạn 4: search hiện đại (cùng mạng E)

| Thay đổi | Kết quả | Quyết định |
|---|---|---|
| Giữ TT giữa các nước (N1a/N1b) | Chưa phân biệt được với N (100 cặp, 50k nút/nước) | Không dùng |
| **Null move + LMR (cờ 24)** so với search cũ | 71/43/38, **+77 [46; 109]**, H1 sau 76 cặp. Độ sâu 8,4 so với 5,5 | **Giữ** |
| Không giảm LMR ở nút PV (cờ 88) so với 24 | 82/68/96, **−20 [−38; −1]**, H0 (máy Mac). Mất khoảng 1,5 ply | Bỏ |

## 6. Giai đoạn 5: NNUE riêng trên dữ liệu px0

**Dữ liệu:** Pika Xiangqi Zero (px0, Kaggle `pikacat/px0data`, giấy phép ODbL; ghi công, không phát hành lại). 400.039 ván → **32.830.804 thế train** + 671.375 thế val. Bộ lọc: bỏ 16 thế đầu mỗi ván, bỏ thế bên đi đang bị chiếu, bỏ thế mà nước tốt nhất là ăn quân; cứ 50 ván lấy 1 làm val. Chuyển đổi khớp từng byte trên Mac và Windows.

**Mạng XNET:** (1.260 → H) × 2 góc nhìn → 1, SCReLU, lượng tử hóa int16 (QA 255, QB 64). Loss |sigmoid − mục tiêu|^2,5, mục tiêu = λ · kết quả ván + (1 − λ) · Q của MCTS. Train 10 epoch, OneCycle lr 1e-3, batch 16.384.

**Lọc 4 mạng** (30 cặp mỗi mạng, đấu với E + cờ 24):

| Mạng | Rộng | Bucket | λ | W/D/L | Elo | MSE val px0 (q) | Regret cp |
|---|---|---|---|---|---|---|---|
| **x128b1_l50** | 128 | 1 | 0,5 | 27/12/21 | +35 [0; 76] | 0,0156 | 103,2 |
| x128b8_l50 | 128 | 8 | 0,5 | 23/14/23 | 0 [−41; 47] | 0,0147 | 84,7 |
| x128b8_l25 | 128 | 8 | 0,25 | 24/16/20 | +23 [−6; 53] | 0,0143 | 83,7 |
| x256b8_l50 | 256 | 8 | 0,5 | 26/14/20 | +35 [6; 70] | 0,0143 | 90,9 |

**SPRT `x128b1_l50` với E, cùng cờ 24: 60/28/32, +83 Elo [53; 114], H1 sau 60 cặp.** Chậm hơn E chỉ khoảng 4%.

Mạng thắng lại có MSE và regret offline tệ nhất trong bốn mạng, thêm một lần chỉ số offline không dự đoán được Elo.

**DAgger vòng 1** (học thêm từ thế trong ván của chính bot):
- Dữ liệu: 3.000 ván → 125 nghìn thế, nhãn Pikafish depth 12.
- Kết quả: dg1 **−8 [−22; 6]**; mạng đối chứng (không thêm thế mới) +1 [−13; 15].
- Mạng có học được thế của chính nó (MSE trên các thế đó 0,0171 → 0,0159), nhưng không ra Elo. **Giữ `x128b1_l50`.**

## 7. Giai đoạn 6: gói search trên nền NNUE

Mạng `x128b1_l50`, 10+0,1, 6 job.

| Trận | W/D/L | ΔElo [95%] | SPRT | Quyết định |
|---|---|---|---|---|
| **Quản lý thời gian** (1048) với 24 | 62/43/43 | **+45** [19; 71] | H1 | **Giữ** |
| RFP (280) với 24 | 149/120/131 | +16 [1; 30] | chưa kết luận | thử lại trên nền 1048 |
| Check extension (152) với 24 | 153/100/147 | +5 [−10; 21] | chưa kết luận | |
| Aspiration window (536) với 24 | 146/112/142 | +3 [−11; 18] | chưa kết luận | Không dùng |
| **RFP trên nền TM: 1304** với 1048 (A + B + C) | 136/93/105 | **+32** [15; 50] | H1 | **Giữ** |
| Biên RFP 80 với 120 | 83/80/99 | −21 [−40; −4] | H0 | giữ 120 |
| Biên RFP 160 với 120 | 157/153/168 | −8 [−21; 5] | H0 | giữ 120 |
| Check extension nhẹ, d ≥ 3 (5400) | 221/194/229 | −4 [−15; 6] | H0 | Bỏ |
| Check extension nhẹ, chỉ nút PV (3352) | 144/109/144 (198 cặp) | ±0 | bị ngắt, LLR −1,07 | Bỏ |

Ở độ sâu cố định 8, check extension tăng số nút 16–45%. Ở 10+0,1, độ sâu mất đi thiệt hơn phần nhìn thêm nước chiếu.

## 8. Giai đoạn 7: hình học cờ tướng (ý tưởng riêng cho cờ tướng)

### Ý 1: bộ sinh nước nhanh (`engine/native/xmovegen.h`)

Tướng không bao giờ rời cung và cờ tướng không có quân đi chéo xa. Vì vậy, khi không bị chiếu, nước của một quân không phải tướng chỉ có thể làm lộ tướng nếu nó:
- rời một ô trên hàng hoặc cột của tướng (xe, ngòi pháo, lộ mặt tướng);
- đứng vào một ô trên hàng hoặc cột đó (thành ngòi pháo);
- rời một ô chéo cạnh tướng (chân mã, mắt tượng).

Mọi nước khác hợp lệ mà không cần kiểm tra. Ngoài ra, quiescence chỉ sinh nước ăn quân.

- **Kiểm chứng:** khớp `legal()` gốc trên 3,8 triệu thế (134 triệu nước), cùng thứ tự nước, nên search khớp từng nút.
- **Tốc độ:** ×2,1 (cờ 1304 từ 1,09M lên 2,31M nút/giây).
- **Đấu thật:** cùng cờ 1304, 78/50/50, **+55 Elo [31; 82], H1**. Độ sâu 11,2 so với 10,2.

### Ý 2: số đo trên ván thật (527.753 thế từ 6.662 ván)

| Đại lượng | Giá trị |
|---|---|
| Nước giả hợp lệ mỗi thế | 30,1, trong đó 11,7% bất hợp lệ |
| Nước vẫn cần kiểm tra lộ tướng với bộ sinh mới | **51,4%** (bộ cũ: 100%) |
| Thế bên đi đang bị chiếu | 10,3% |
| Nước hợp lệ có chiếu | 3,6% |
| Nước **được đi** có chiếu | **11,3%**, gấp 3,2 lần |

Dòng cuối là lý do các kỹ thuật cắt tỉa dưới đây không bao giờ bỏ nước chiếu.

### Cắt tỉa nước yên tĩnh và SEE

| Trận | W/D/L | ΔElo [95%] | SPRT | Quyết định |
|---|---|---|---|---|
| **LMP (9496) với 1304** | 351/297/320 | **+11** [3; 20] | H1 (484 cặp) | **Giữ** |
| Futility (17688) với 1304 | 232/197/211 | +11 [2; 21] | H1 (320 cặp) | |
| LMP + futility (25880) với LMP | 346/311/343 | +1 [−8; 9] | không kết luận, LLR −2,09 | Bỏ futility |
| SEE trong quiescence (42264) với 9496 | 118/99/129 | −11 [−25; 3] | H0 (173 cặp) | Bỏ |

- **Futility:** một mình có lợi, nhưng thêm vào LMP thì không cộng thêm. Hai kỹ thuật cùng cắt những nước yên tĩnh cuối danh sách ở nút gần lá.
- **SEE trong quiescence:** chỉ sâu thêm 0,2 ply mà chậm đi 6%. Phỏng đoán (chưa đo): trong cờ tướng, một nước ăn quân "thiệt" theo SEE vẫn có thể mở hoặc tạo ngòi pháo, hoặc chiếu. SEE chỉ nhìn chuỗi đổi quân trên một ô nên không thấy các đòn này.

### Ý 3: NNUE theo vị trí tướng trong cung (offline)

Tướng chỉ có 9 ô, nên đặc trưng "quân–ô theo ô tướng" chỉ cần 9 × 1.260 = 11.340 (cờ vua cần 64 × 640 = 40.960). Mạng được tách đôi: W[quân-ô] + V[ô tướng, quân-ô], V bắt đầu từ 0. Hai mạng train trên cùng 32,8 triệu thế, cùng seed và lịch train.

| Chỉ số (epoch 10) | Mạng thường | Theo vị trí tướng | Chênh |
|---|---|---|---|
| Số tham số | 162 nghìn | 1,61 triệu | ×10 |
| Loss train | 0,01293 | 0,01175 | −9% |
| MSE val px0 (q / kết quả ván) | 0,01557 / 0,05906 | 0,01553 / 0,05901 | −0,3% / −0,1% |
| MSE val của ta | 0,01845 | 0,01871 | +1,4% |
| Regret chọn nước tĩnh (425 thế) | 96,1 cp | 78,6 cp | −18%, ổn định qua mọi epoch |
| Tỷ lệ chọn đúng nước tốt nhất | 32,7% | 34,4% | +1,6 điểm |

Mạng thường của lần chạy này lặp lại gần đúng `x128b1_l50`, nên phép so sánh đáng tin.

Đọc kết quả: mạng học thêm được thông tin và chọn nước tốt hơn, nhưng với 33 triệu thế chưa tổng quát hóa tốt hơn. Chưa đo Elo, vì cần sửa `xnet.h` (mỗi bên phải biết ô tướng của mình và tính lại accumulator khi tướng đi). Đây là bằng chứng sơ bộ, để làm hướng phát triển tiếp.

## 9. Đối chiếu với engine bên ngoài

Tất cả ở 10+0,1, 100 ván với Fairy và 40 ván mỗi mức với Pikafish, khai cuộc A + B.

**Fairy-Stockfish 14 largeboard** (1 luồng, hash 16 MB, hàm đánh giá viết tay):

| Bot của ta | Fairy skill | W/D/L | Điểm | Ghi chú |
|---|---|---|---|---|
| `x128b1_l50` + cờ 24 (29/11) | 14 | 48/10/42 | 0,530 [0,470; 0,590] | ngang |
| `x128b1_l50` + cờ 24 | 17 | 55/7/38 | 0,585 [0,525; 0,650] | hơn |
| `x128b1_l50` + cờ 24 | 20 (tối đa) | 34/15/51 | 0,415 [0,365; 0,460] | kém |
| **Bot chốt (cờ 9496)** | **20 (tối đa)** | **46/21/33** | **0,565 [0,525; 0,605]** | **+45 Elo [17; 74]** |

Fairy search sâu khoảng 23 ply, còn bot của ta khoảng 11 ply. Mạng NNUE bù được chênh lệch độ sâu đó.

**Pikafish 2026-09-06 giới hạn độ sâu** (`research/search/pikafish_proxy.py`; bản này không có tùy chọn Skill Level):

| Pikafish | W/D/L | Điểm | ΔElo [95%] | Nút mỗi nước: Pikafish / ta |
|---|---|---|---|---|
| Độ sâu 3 | 25/9/6 | 0,738 | +179 [117; 255] | 223 / 184 nghìn |
| Độ sâu 5 | 23/9/8 | 0,688 | +137 [70; 215] | 593 / 273 nghìn |
| Độ sâu 7 | 16/13/11 | 0,562 | +44 [0; 89] | 1.214 / 284 nghìn |
| Độ sâu 9 | 14/8/18 | 0,450 | −35 [−98; 26] | 2.794 / 284 nghìn |

Bot chốt ngang Pikafish độ sâu khoảng 8. Ở mức hòa, Pikafish dùng ít hơn khoảng 100 lần số nút: khoảng cách lớn nhất nằm ở search. Pikafish có sắp xếp nước tốt hơn nhiều (lịch sử theo chuỗi nước, nước đáp trả, SEE), LMR phụ thuộc lịch sử, singular extension, ProbCut, và tham số được tinh chỉnh qua hàng vạn ván.

## 10. Ván người – bot (30/11)

Người chơi cầm Đỏ thắng bot chốt, bot nghĩ 1 giây mỗi nước. Fairy-Stockfish chấm lại từng nước:

- Đến nước 41 ván gần cân bằng (Fairy: Đỏ hơn 16–74 cp).
- Ba nước liên tiếp của Đen làm hỏng ván:

| Nước | Bot đi | Fairy đề xuất | Đánh giá cho Đỏ (theo Fairy) |
|---|---|---|---|
| 42 | e7a7 (pháo rời trung lộ) | c5c4 | +74 → +312 |
| 44 | a7a2 | c5c4 | +188 → +568 |
| 46 | c3c1 | c3b3 | +638 → +1116 |

- Từ nước 50 Đỏ chiếu bí chắc chắn. Các nước "kỳ quặc" cuối ván là cách kéo dài nhất; gần như trùng hết nước của Fairy.
- Nghĩ 5 giây hay 15 giây (độ sâu 15–16), bot **vẫn chọn e7a7**. Lỗi nằm ở đánh giá, không phải độ sâu: từ khoảng nước 30, bot tự chấm −250 đến −500 khi Fairy chỉ thấy khoảng −40. Tin mình đang thua nên bot chọn nước liều.

## 11. Bài học

1. **Dữ liệu quan trọng hơn kích thước mạng:**
   - mục 4: 15 nghìn → 1 triệu thế;
   - mục 6: 1 triệu → 33 triệu thế, +83;
   - mục 8: mạng ×10 tham số nhưng không tổng quát hóa thêm.
2. **Chỉ số offline không thay được đấu thật:**
   - mục 3: offline tốt hơn mà −92 Elo;
   - mục 6: mạng thắng có chỉ số offline kém nhất;
   - mục 6, DAgger: học thêm thế của chính mình mà không ra Elo.
3. **Ở đồng hồ nhanh, tốc độ là sức mạnh:** bộ sinh nước nhanh +55 mà không đổi một nút search. Các mở rộng làm tăng số nút (check extension) đều thua.
4. **Kỹ thuật cờ vua không tự động đúng cho cờ tướng:** SEE thua có lẽ vì pháo. Ngược lại, khai thác đúng hình học riêng (cung tướng, không có quân đi chéo xa) cho mức tăng lớn nhất trong giai đoạn search.
5. **Kết quả âm cũng có giá trị** khi đo đúng: futility thêm vào LMP, SEE, check extension, aspiration, đổi biên RFP, DAgger.

## 12. Hạn chế và hướng phát triển

- Mọi trận đều ở đồng hồ nhanh 10+0,1; chưa đo ở thời gian dài.
- Chưa đo trực tiếp bot chốt với bot N ban đầu. Tổng tiến bộ chỉ suy ra từ chuỗi SPRT.
- Chưa cài luật chiếu dai và bắt dai (đang coi lặp 3 lần là hòa).
- Không có cách quy đổi sang trình độ người chơi; không nên gán danh hiệu.
- Các bước tiếp theo, xếp theo mức hứa hẹn:
  1. Sắp xếp nước tốt hơn (nước đáp trả, lịch sử theo chuỗi nước), LMR theo lịch sử.
  2. Đưa mạng theo vị trí tướng vào engine và SPRT.
  3. Thêm dữ liệu để dùng mạng lớn hơn.
  4. Luật chiếu dai và bắt dai.

## Phụ lục A: các cờ search (`engine/native/xtree.c`)

| Giá trị | Tên | Nội dung | Trong bot chốt |
|---|---|---|---|
| 8 | null | Null move pruning (R = 2, hoặc 3 khi d ≥ 6) | có |
| 16 | lmr | Late move reductions | có |
| 64 | lmr_nopv | Không giảm ở nút PV | không (−20) |
| 128 | checkext | Check extension | không |
| 256 | rfp | Reverse futility pruning, biên 120 · d, d ≤ 6 | có |
| 512 | asp | Aspiration window | không |
| 1024 | tm | Quản lý thời gian (mềm 0,7×, cứng 2,5×) | có |
| 2048 / 4096 | checkext_pv / _deep | Check extension nhẹ | không |
| 8192 | lmp | Late move pruning, nước thứ ≥ 3 + d², d ≤ 3 | có |
| 16384 | futility | Futility pruning | không |
| 32768 | qsee | Bỏ nước ăn quân có SEE âm trong quiescence | không |

9496 = 8 + 16 + 256 + 1024 + 8192.

## Phụ lục B: nơi chứa kết quả

| Nội dung | Vị trí |
|---|---|
| Báo cáo chính (A–E, NE, Fairy skill 5) | `research/distill/`, `runs/final-*` |
| Search: null + LMR, các cờ | `research/search/README.md`, `runs/sprt-*` |
| NNUE, px0, kế hoạch | `research/nnue/PLAN.md`, `research/team_jobs/results/big/` |
| DAgger | `research/team_jobs/results/dagger-r1/` |
| SPRT các cờ | `research/team_jobs/results/flagtest/`, `research/team_jobs/logs/flagtest.log` |
| Mạng theo vị trí tướng | `research/team_jobs/results/palace/` (nhánh `ket-qua-viec7`) |
| Đấu Fairy / Pikafish | `runs/fairy-x128b1-*`, `runs/pikafish-f9496-D*` |
| Số đo hình học | `research/search/geometry_dump.py`, `geometry_stats.c` |
| Chơi với bot chốt | `python -B engine/ladder_live.py --bot X --ms 1000 --open` (cần DLL từ `research/team_jobs/run.py setup`) |
