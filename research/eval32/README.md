# Thí nghiệm 3 · Tích hợp evaluator 32 chiều vào N

Lần đầu đưa mạng nhỏ (residual 32 chiều, pilot ở `research/eval_pilot`) vào search C của N, sau đó đấu thật.

**Kết quả:**
- N-scale (5/8 × N) ngang N: −3,5 Elo.
- N+32 (mạng V1) **thua N −92,5 Elo** (`runs/eval32-native-j4`).
- Chẩn đoán ở `diagnosis_n32/REPORT.md`: MAE giữa các thế tốt hơn, nhưng sau quiescence mạng xếp các nước cùng cha kém hơn N (Top-1 −9,1 điểm %). Phát hiện này dẫn tới thí nghiệm `research/distill`.

Manifest baseline: `baseline_manifest.json`. Các lệnh dưới đây chạy từ gốc repo.

## Chạy trong PowerShell

```powershell
.\research\eval32\CHAY_EVAL32.bat
```

Hoặc dùng trực tiếp Python:

```powershell
python -B -u research/eval32/experiment.py all
```

Lệnh `all` chạy lần lượt audit → tạo manifest/gán nhãn → train → build/kiểm thử/benchmark native → mở chỉ số offline sau khi khóa model → arena → báo cáo. Phần arena có **200 ván** với đồng hồ **10 giây cho mỗi bên trong cả ván + 0,1 giây mỗi nước**, không phải 10 giây mỗi nước. Thời gian hoàn thành tùy CPU và độ dài ván. Giữ CPU rảnh khi lấy số đo native và đấu.

Trên máy này NumPy, SciPy, PyTorch CPU, Zig 0.13 và teacher Windows đã sẵn sàng. Trên máy khác:

```powershell
python -m pip install -r research/requirements.txt
python -B -u research/eval32/experiment.py doctor
```

`build.py` tìm Zig trong thư mục toolchain đi kèm, hoặc package `ziglang` đã cài. Có thể chỉ định `--zig C:\tools\zig\zig.exe`. Mặc định dùng [Pikafish 2026-09-06 chính thức](https://github.com/official-pikafish/Pikafish/releases/tag/Pikafish-2026-09-06); nếu chưa có thì bước data tải gói đã cố định phiên bản. Có thể truyền cặp `--engine PATH --net PATH` cùng nhau cho teacher riêng. Cache từ teacher khác bị từ chối; cần bản thí nghiệm mới để không ghi đè nhãn đã có.

## Chạy từng mốc và tiếp tục khi bị ngắt

```powershell
python -B -u research/eval32/experiment.py audit
python -B -u research/eval32/experiment.py data
python -B -u research/eval32/experiment.py train
python -B -u research/eval32/experiment.py native
python -B -u research/eval32/experiment.py offline
python -B -u research/eval32/experiment.py arena
python -B -u research/eval32/experiment.py report
```

Chạy theo thứ tự trên khi bắt đầu mới. Đóng VS Code hoặc Ctrl+C rồi chạy lại **cùng lệnh** để tiếp tục. SQLite commit từng nhãn, train lưu trọng số/Adam/RNG sau từng epoch, arena lưu từng ván. Ván đang dở sẽ chạy lại. Không cần thêm `--resume`; runner cũ của Elo tự dùng ván đã lưu và từ chối cấu hình/code/binary khác. Nếu muốn một giải mới với cùng model:

```powershell
python -B -u research/eval32/experiment.py arena --arena-out runs/eval32-arena-02
python -B -u research/eval32/experiment.py report --arena-out runs/eval32-arena-02
```

Log hiện ngay trong terminal và được ghi xuống `research/eval32/results/logs/`. Trạng thái gần nhất nằm ở `research/eval32/results/progress.json`. Không sửa code hoặc model giữa một giải đang chạy; chọn thư mục mới nếu thay đổi. Kết quả offline có receipt khóa hash model trước khi đọc test; nếu đổi model sau khi mở test, công cụ từ chối dùng lại kết quả để tránh giả vờ test còn niêm phong.

## Đầu ra

- `research/eval32/results/report.html`: báo cáo tiếng Việt gồm ba bảng offline, native và sức chơi; mục chưa chạy ghi rõ “chưa chạy”.
- `results/labels/{old-training,old-test,arena,holdout}`: metadata, SQLite cache và JSON nhãn. Mỗi nhãn ghi FEN, cp/mate, phía nhìn, depth yêu cầu/thực tế, bestmove, SHA executable và NNUE. Teacher chạy một thread mỗi worker, reset giữa các thế, retry tối đa ba lần.
- `results/training/<cấu-hình>/<seed>/`: cấu hình, history, `latest.pt` để resume, `best.bin`, `best16.bin` và metadata.
- `research/eval32/selected/student32.bin`: **đúng một** checkpoint đã chọn bằng validation cho arena. `metadata.json` ghi format/scale/rounding/hash.
- `results/native_verification*.json`, `clock_smoke.json`, `native_benchmark.json`: kiểm thử và median ba lần đo.
- `runs/eval32-native`: 200 game JSON, cấu hình, report đối đầu cập nhật sau mỗi ván. Bước `report` thêm `summary.json` với W/D/L, thua hết giờ, ΔElo, khoảng Hoeffding và bootstrap theo cặp.

## Những kiểm soát đã chốt trước khi đo test

**Tái lập pilot.** Pilot cung cấp nằm ở `research/eval_pilot` và blob 40.428 byte cho MAE 201,97475 cp trên validation gốc. Script `audit.py` không chạy lại optimizer để ghi đè pilot. Nó đọc đúng blob và tái tính bằng accumulator nguyên, đồng thời báo cả kết quả residual chưa làm tròn và điểm nguyên khi triển khai. Số float 201,92097 trong log lịch sử chỉ được xem là log, không phải float model vừa được tái huấn luyện. Calibration train-only 0,622750 và đối chứng cố định 0,625 là hai hệ số khác nhau.

**Rò rỉ do đối xứng.** Corpus gốc không trùng FEN nguyên dạng giữa các split, nhưng có 18 canonical train/val, 26 train/test và 2 val/test sau chuẩn hóa bên đi + lật trái/phải. Pilot và các lượt `old_original/old_scaled` trong results/training là số liệu lịch sử/thăm dò trước audit; **không đưa chúng vào kết quả test sạch hay arena chính**. `splits.py` ưu tiên test > validation > train, loại thế ở tập ưu tiên thấp nếu trùng canonical và bỏ trùng trong từng split. Chỉ dùng hình học FEN test để lọc, không đọc score test. `split_audit_*.json` ghi rõ số bị loại, số mẫu và số ván còn lại. Bảng E/pilot lịch sử cũng không được báo trên test cũ vì có thể đã học các thế đối xứng của nó.

**Arena 500 ván cũ.** Biên bản nằm trong HTML `research/eval32/XiangqiLab_500_van.html`; audit dựng lại trước mỗi nước và kiểm tra hợp lệ. Tổng 32.883 lượt tương ứng 30.499 FEN/canonical duy nhất, thuộc 50 nguồn khai cuộc, không phải 32.883 mẫu độc lập. Cả 500 ván dùng khai cuộc của test cũ. Dữ liệu bổ sung lấy tối đa 20 thế từ mỗi group (1.000 ứng viên trước lọc nhãn), gộp hai màu, mọi matchup chung nguồn khai cuộc và union các nguồn nối bởi transposition canonical. Không đưa thế trùng corpus cũ vào dữ liệu thêm. Chia group 80/20; nhãn arena-val giữ riêng, không đưa vào gradient hoặc chọn model.

**Teacher đổi phiên bản.** Gói cũ dùng commit `0e963991...`, NNUE hash `071aef...`. Teacher tải mới là bản 2026-09-06, NNUE khác. Vì thế pipeline có đối chứng cầu nối: gán lại nhãn corpus train/validation cũ bằng cùng teacher mới, rồi mới so với mô hình thêm arena. Cả hai dùng cùng tập validation đã lọc và cùng teacher. Không diễn giải chênh lệch giữa teacher cũ/mới thành tác dụng thêm dữ liệu.

**Bốn cấu hình train mới, ba seed/cấu hình, tối đa 32 epoch:** `clean_original` (nền 1, nhãn cũ), `clean_scaled` (nền 5/8, cùng nhãn), `matched_scaled` (nền 5/8, corpus cũ gán lại nhãn), `augmented_matched_scaled` (cấu hình trước + arena-train). Có đối chứng chọn trong 16 epoch đầu từ chính trajectory để không lẫn hiệu quả đổi nền với tăng epoch. Seed cố định 3160/3161/3162. Checkpoint dùng **Spearman validation từ trọng số lượng tử hóa**, hòa thì MAE sau calibration fit train-only, rồi epoch sớm hơn. Không dùng MAE/Spearman test, kết quả arena hoặc nhãn holdout để chọn. Các lượt train mới dùng PyTorch thay cho NumPy của pilot; baseline 1 và 5/8 trong đối chứng mới dùng cùng implementation.

**Hai phép đánh giá cuối.** (a) Các model corpus-only sạch được đo trên 2.726 thế test cũ sau khi loại mate/|cp|>1500 cho hồi quy. (b) Model thêm arena chỉ được đo trên holdout mới độc lập nguồn khai cuộc. Holdout hiện có 290 thế từ 100 source game mới, tách khỏi 50 nguồn khai cuộc arena mới. Mọi FEN mẫu mới được kiểm tra không trùng canonical với toàn corpus và các thế của 500 ván cũ. Hệ số calibration báo cáo fit trên train của checkpoint rồi khóa. Kết quả cuối dùng blob nguyên và rounding như C; bootstrap theo group. Các cặp độc lập là giả định thống kê, không bảo đảm mọi thế trong một ván độc lập.

## Search, accumulator và quy ước điểm

N giữ DLL và mã gốc. `engine/ladder_uci.py --native` vẫn đi qua `ladder_tree.NativeSearch` → `engine/native/tree.c:bestmove`. N-scale/N+32 dùng `--static-eval` → `ladder_tree32.NativeSearch32` → `tree_eval32.c:bestmove_eval32`. File C thứ hai là bản sao của search gốc, thay điểm tĩnh tại lá và quiescence, thêm accumulator trong chính push/pop dùng ở hai đường này. Không thay PVS, ordering, TT, quiescence, luật mate/draw hoặc `ladder_uci.budget`.

N-scale tính `whole_handwritten_score * 5 / 8` bằng chia nguyên C về 0. N+32 cộng residual đúng một lần vào nền đó, rồi nhân side khi trả điểm theo lượt. Mate/draw không đi qua phép đổi thang. Hai accumulator int32 chưa clamp cộng/trừ hàng embedding ở ô đi, ô đến và quân bị ăn. Khi đánh giá mới clamp [0,128], nhân head int8 và scale float32 được nâng lên double, làm tròn gần nhất với nửa đơn vị ra xa 0. Metadata mô tả cách đọc chính xác. Blob 40.428 byte không bao gồm RAM search/accumulator hay code engine.

Build có bản release và bản checked: checked dựng lại accumulator từ bàn cờ và `abort` nếu khác tại **mọi static_eval, kể cả quiescence**. `verify32.py` kiểm cả trace ăn quân/đổi bên/undo về gốc, baseline N không đổi, monotone root score của N-scale và FEN tái lập nếu khác nước vì thêm hòa điểm do làm tròn. Benchmark dùng cùng CPU, tập validation và thứ tự bản xáo trộn cố định; báo median 3 lượt cho push/pop, leaf eval, fixed-depth search và search theo đồng hồ. Chỉ tuyên bố nền tảng thực chạy trong artifact; bản này đã build/check trên Windows x64.

## Arena và demo

Lệnh trực tiếp tương đương mốc arena:

```powershell
python engine/ladder_match.py --bots N N-scale N+32 --skills --matchups N:N-scale N:N+32 --pairs 50 --base 10 --inc 0.1 --jobs 1 --limit 160 --openings research/eval32/results/new_openings.json --out runs/eval32-native
```

Cùng 50 khai cuộc mới cho hai matchup; mỗi cặp hai màu. `--skills` rỗng để không tải Fairy ngoài phạm vi. Hết nước hợp lệ là thua, lặp ba lần hoặc đủ 160 lượt đi đơn tính hòa; chưa phân xử đầy đủ trường chiếu/trường tróc. Đồng hồ tính cả thời gian phản hồi UCI, chỉ cộng increment sau nước hợp lệ/đúng giờ. Smoke test có engine chậm giả lập để kiểm thua hết giờ cả hai màu. ΔElo chỉ tương đối trong điều kiện đo. Khoảng Hoeffding theo cặp là khoảng chính; bootstrap bổ sung có thể suy biến nếu mọi cặp giống nhau. Khoảng còn chứa 50% thì ghi “chưa phân biệt được”; không suy ra tương đương.

Để chạy nhanh bằng 4 cặp song song, dừng hẳn giải đang chạy rồi gọi `.\research\eval32\CHAY_DAU_NHANH.bat`. Đây là cách đã tạo kết quả chính của thí nghiệm này. Lệnh này dùng model đã train, giữ đồng hồ 10 + 0,1 và tạo giải riêng tại `runs/eval32-native-j4`. Lần đầu chạy lại từ 0/200; không cộng lẫn các ván của giải 1 job. Gọi lại cùng lệnh sẽ tiếp tục giải 4 job đã lưu. Không chạy đồng thời hai launcher. Số job được ghi trong config và báo cáo; tốc độ và sức chơi theo đồng hồ có thể chịu ảnh hưởng tranh chấp CPU khi chạy song song.

Sau khi chạy xong `train` và `native`, mở demo rồi chọn chế độ người chơi:

```powershell
python engine/ladder_live.py --bot N --ms 500
python engine/ladder_live.py --bot N-scale --ms 500
python engine/ladder_live.py --bot N+32 --ms 500
```

Mở http://127.0.0.1:8766. Chỉ chạy một server ở cùng cổng; không cần `--open`. Giao diện hiển thị tên evaluator đã chọn. Mặc định N gốc được giữ nguyên cho đến khi arena cung cấp bằng chứng đổi demo. Chưa làm mạng 48 chiều, đặc trưng pháo–tướng hoặc loss pairwise.

Kiểm tra nhỏ không cần chạy giải:

```powershell
python -B -u research/eval32/test_contracts.py
python -B -u research/eval32/verify32.py
$env:XQLAB_EVAL32_VERIFY='1'
python -B -u research/eval32/verify32.py
Remove-Item Env:XQLAB_EVAL32_VERIFY
python -B -u research/eval32/clock_smoke.py
```

Đừng dùng DLL checked cho benchmark tốc độ/arena: nó cố ý rebuild ở mọi lần đánh giá. Runner chính xóa biến môi trường checked khi chạy phần đo.
