# Thí nghiệm 2 · Pilot hàm đánh giá tĩnh trên CPU

Thử offline trước khi đưa vào engine. Câu hỏi: một mạng residual 32 chiều có dự đoán điểm Pikafish tốt hơn bảng điểm vị trí tuyến tính không? Có: MAE 202 cp so với 234 cp. Blob `student32.bin` ở đây chính là mạng V1 mà `research/eval32` đưa vào N.

Cần Python 3.10+ và NumPy. Script dùng `engine/board.py`, `engine/dataset.py` và dữ liệu trong `data/` ở gốc repo (`positions.jsonl.gz`, `ladder_scores.jsonl.gz`). Chạy lần lượt:

    python research/eval_pilot/linear.py
    python research/eval_pilot/student.py

Hai script ghi đè các đầu ra cùng tên (`student32.bin`, log) trong thư mục này. Không cần tải Pikafish. Nếu muốn khớp cấu hình chạy gốc, dùng một luồng OpenBLAS và seed 3160. Sai số số học có thể thay đổi nhẹ theo NumPy/BLAS.

## Dữ liệu và lựa chọn mô hình

Nhãn centipawn từ tìm kiếm Pikafish depth 8; loại nhãn mate và |cp| > 1.500. So sánh trên 16.334 thế train, 2.101 validation (63 ván validation). Các thế từ một ván thuộc cùng split. Chọn ridge trong {3,30,300} hoặc checkpoint theo MAE validation. Số đo là thăm dò trên validation, chưa đo sức chơi hay thời gian NNUE thực tế.

linear.py khớp lại bảng quân–ô từ điểm dư so với đánh giá viết tay. Đối chứng thứ hai thêm 12 đặc trưng quan hệ tấn công quanh tướng. student.py dùng 14 loại quân có màu × 90 ô, hai góc nhìn chia sẻ cùng embedding 32 chiều. Mạng học điểm dư so với đánh giá viết tay bằng Huber (đơn vị huấn luyện 400 cp), Adam, lật trái/phải ngẫu nhiên. Chạy 16 epoch. Sau huấn luyện, chuyển trọng số sang số nguyên và tính lại MAE qua accumulator nguyên. Linear và student cùng dùng danh sách mẫu, nhãn và thước đo.

## Định dạng little-endian của student32.bin

| Thành phần | Kiểu | Bytes |
|---|---|---:|
| Magic XQLAB032 | 8 ký tự | 8 |
| Embedding | 1260 × 32 int8 theo thứ tự hàng | 40320 |
| Bias accumulator | 32 int16 | 64 |
| Head | 32 int8 | 32 |
| Scale của head | float32 | 4 |

Với mỗi góc nhìn, cộng bias và các hàng embedding đang hoạt động bằng int32 rồi clamp về [0,128]. Điểm dư từ phía Đỏ là tích vô hướng (acc_Đỏ_clamp − acc_Đen_clamp) với head, nhân scale × 400/128. Cộng điểm dư vào điểm viết tay, đổi dấu ở lượt Đen. Giữ accumulator chưa clamp khi cập nhật hoặc hoàn tác. Code tham chiếu xây lại tổng từ bàn cờ để kiểm tra kết quả lượng tử hóa. Pilot chưa đưa mô hình này vào engine đấu thật.

## Kết quả và giới hạn

| Phiên bản | MAE validation (cp) |
|---|---:|
| Bảng vị trí học | 234,446 |
| Bảng vị trí + 12 đặc trưng quan hệ tuyến tính | 233,098 |
| Student 32, float | 201,921 |
| Student 32, accumulator nguyên | 201,975 |

Khoảng bootstrap theo ván cho delta student-nguyên trừ bảng vị trí: [−42,62; −22,61] cp. Đây là khoảng thăm dò, có điều kiện trên checkpoint đã chọn; không bao quát bất định do chọn model hay seed. Không suy Elo từ MAE.

Mốc đối chiếu dung lượng là file pikafish.nnue 50.308.806 bytes đi với bản nguồn Pikafish 0e96399168614a9b871ef236f9fe113fb33f0f6f. Student 40.428 bytes là blob trọng số; engine, mã luật, hàm đánh giá viết tay, accumulator và bộ nhớ tìm kiếm tính riêng.

Nguồn: https://github.com/official-pikafish/Pikafish · https://www.pikafish.com/wiki/en/reference/evaluation.html · https://arxiv.org/abs/1711.09667
