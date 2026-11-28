# Ghi chú tham khảo: NNUE, search và kiểm định (2026-11-28)

Tổng hợp từ tài liệu công khai để thiết kế NNUE và search của XiangqiLab theo thực hành đã được kiểm chứng. Chỉ dùng ý tưởng và thông số thiết kế, không chép code. Số liệu Elo trong các nguồn phần lớn không kèm thí nghiệm, nên coi là định hướng.

## Nguồn đã đọc

- Pikafish (engine cờ tướng mạnh nhất, nhánh từ Stockfish): `src/nnue/nnue_architecture.h`, `features/k6h4.*`, `features/full_threats.*`, `nnue_common.h`, `nnue_feature_transformer.h`, `layers/sqr_clipped_relu.h`, `network.cpp`; README và wiki tại <https://github.com/official-pikafish/Pikafish>.
- Stockfish nnue-pytorch: <https://github.com/official-stockfish/nnue-pytorch/blob/master/docs/nnue.md> (đọc hết), `docs/nnue_architecture_history.md`, wiki (train.py, training datasets), `config.py`, `model/config.py`.
- Bộ train bullet: <https://github.com/jw1912/bullet>, `docs/1-basics.md` đến `4-saved-networks.md`, `examples/simple.rs`, `examples/progression/1..4`.
- Chessprogramming wiki: NNUE, Late Move Reductions, Null Move Pruning, Sequential Probability Ratio Test.

Chưa lấy được: repo trainer của Pikafish (404), bộ dữ liệu Pika Xiangqi Zero (Kaggle), file optimizer của nnue-pytorch (404).

## 1. Kiến trúc Pikafish (mốc tham chiếu cho cờ tướng)

| Thành phần | Pikafish |
| --- | --- |
| Đặc trưng quân–ô (K6H4) | 689 cặp quân–ô hợp lệ (quân chỉ tính trên ô nó có thể đứng) × 6 bucket vị trí tướng × 4 khối = 16.536 |
| Bucket tướng | Cung 9 ô gộp còn 6 bằng cách lật ngang cột F sang D; tướng luôn ở cột D hoặc E |
| 4 khối | Phe mình còn xe hay không × còn mã hoặc pháo hay không |
| Đặc trưng đe dọa (FullThreats) | 45.547: (quân tấn công, ô đi, ô đến, quân bị tấn công), tối đa 64 đặc trưng bật |
| Accumulator | L1 = 1024 mỗi phía, nhân cặp hai nửa (pairwise) còn 512, ghép phía bên đi trước |
| Các lớp sau | 1024 → 32 → 32 → 1, có skip connection từ lớp đầu |
| Layer stacks | 32 bộ trọng số, chọn theo số xe hai bên và số mã+pháo hai bên |
| Lượng tử hóa | Trọng số FT int8, accumulator int16, FtMaxVal 255, WeightScaleBits 6 |
| Dữ liệu | Pika Xiangqi Zero (kiểu Lc0), "hàng triệu thế ở độ sâu vừa phải" |

## 2. Lộ trình bullet khuyên cho người mới

1. `(768 → 128)×2 → 1`, SCReLU, ghép theo bên đi.
2. Thêm 8 output bucket theo vật chất, L1 = 512.
3. Thêm input bucket theo vị trí vua + factoriser (gộp khi xuất), L1 = 1024.
4. Nhiều lớp ẩn: làm cuối cùng; "không dễ để không mất Elo vì chậm".

- "Thường có lợi hơn nếu chỉ tăng lớp ẩn đầu tiên (tới ít nhất 1024)".
- "Lúc đầu bạn sẽ không đủ dữ liệu cho HalfKA/HalfKP".
- Mỗi bước phải chứng minh tăng Elo trước khi làm bước sau.

## 3. Hàm loss và train

- **Loss chuẩn:** MSE giữa sigmoid(đầu ra) và mục tiêu = λ·kết quả ván + (1−λ)·sigmoid(cp / scale). Bullet dùng tỉ lệ kết quả ván 0,75 trong ví dụ, scale 400. nnue-pytorch dùng scale khoảng 340–410 tùy engine và dữ liệu, số mũ 2,5–2,6 thay cho 2.
- **Vì sao không học thẳng cp:** gradient lớn, khó tinh chỉnh; sigmoid nén các điểm lớn, vốn ít quan trọng khi chơi.
- **Thông số tham khảo:** AdamW, lr 0,001 giảm cosine; batch 16.384; mỗi "superbatch" khoảng 100 triệu thế; 40–800 superbatch. Kẹp trọng số ±1,98 (±0,99 khi có factoriser).
- **Lọc dữ liệu:** ply ≥ 16, không bị chiếu, |điểm| ≤ 10.000, nước tốt nhất không phải nước ăn quân.
- **Dữ liệu:** Stockfish dùng tự đấu depth 9 ("vẫn là điểm ngọt") hoặc 5.000 nút/nước, tổng cỡ 16 tỉ thế. "Một tệp nhỏ cho mạng yếu hơn." Chất lượng nhãn và khả năng học được là một sự đánh đổi, phải chọn bằng thực nghiệm.
- **So sánh mạng:** validation loss chỉ so được các lượt cùng dữ liệu và cùng loss. Sức mạnh phải đo bằng ván đấu, với nhiều seed.

## 4. Kích hoạt và lượng tử hóa

- SCReLU (kẹp rồi bình phương) được chessprogramming mô tả là phổ biến nhất và cho mạng mạnh nhất. CReLU ít dùng hơn.
- Phổ biến: QA = 255 (accumulator int16), QB = 64 (trọng số đầu ra), SCALE = 400.
- Mạng nhiều lớp có thể yếu hơn ở thể thức ngắn như 10s+0,1s.

## 5. Search

- **LMR:** không giảm khi depth < 3, khi bị chiếu, nước chiếu, nước ăn quân, killer; thường không giảm hoặc giảm ít ở nút PV. Công thức ví dụ: Ethereal 0,7844 + ln d · ln m / 2,4696 (nước yên lặng); Obsidian 0,99 + ln d · ln m / 3,14. Kẹp mức giảm; tìm lại ở độ sâu đầy đủ nếu vượt alpha.
- **Null move:** R = 3–4 cơ bản (nhiều engine 2–3, có thể cộng d/3); không dùng khi bị chiếu hoặc khi chỉ còn tướng và tốt; thường yêu cầu eval ≥ beta; tránh tàn cuộc dễ bị ép nước.

## 6. Kiểm định bằng SPRT

- Bốn tham số: elo0, elo1, α, β; dừng khi LLR chạm ngưỡng.
- Ngưỡng cho engine yếu: [0, 10] (gainer) và [−10, 0] (non-regression); α = β = 0,05.
- Thể thức ví dụ: 8+0,08. Không cần biết trước số ván.

## 7. Áp dụng cho XiangqiLab

| Ta đang làm | Thực hành chuẩn | Việc cần làm |
| --- | --- | --- |
| Huber trên cp/400 | MSE trong không gian sigmoid, scale khoảng 400, số mũ 2,5 | Đổi loss |
| ClippedReLU | SCReLU | Thử SCReLU |
| Mạng E w32, head kiểu "Đỏ trừ Đen" | (đặc trưng → 128..1024)×2 → 1, ghép theo bên đi | Đi theo lộ trình bullet |
| Bucket sĩ tượng | Bucket theo vật chất; Pikafish chọn theo số xe và mã+pháo hai bên | Dùng bucket theo xe, mã, pháo |
| 9 ô cung tướng | Pikafish: 6 bucket nhờ lật ngang + factoriser | Lật ngang và factoriser |
| 1,05M thế, nhãn Pikafish depth 8 | Hàng triệu tới hàng tỉ thế | Dữ liệu là nút thắt chính |
| Arena cố định 100 cặp | SPRT [0, 10] | Thêm SPRT |
| LMR giảm cả ở PV | Không giảm hoặc giảm ít ở PV | Sửa điều kiện |
