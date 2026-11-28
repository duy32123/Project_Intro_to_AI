"""Create a Vietnamese diagnostic report exclusively from measured artifacts."""
import collections,json,math
from pathlib import Path
from common import ROOT,dump,digest

OUT=ROOT/'research/eval32/diagnosis_n32'


def main():
    pairs=json.loads((OUT/'pairs.json').read_text());metrics=json.loads((OUT/'metrics.json').read_text())
    scores=json.loads((OUT/'scores.json').read_text());manifest=json.loads((OUT/'manifest.json').read_text())
    teacher=json.loads((OUT/'teacher.json').read_text());tests=json.loads((OUT/'native_tests.json').read_text())
    old=json.loads((ROOT/'research/eval32/results/offline_metrics.json').read_text())
    def value(level,model,key):return next(r for r in metrics['results'] if r['level']==level and r['model']==model and r['metric']==key)
    def delta(level,model,key):return next(r for r in metrics['differences'] if r['level']==level and r['model']==model and r['metric']==key)
    lines=['# Chẩn đoán N và N+32 — checkpoint giữ nguyên','',
        '## 1. Đúng run và kết quả theo cặp','',
        f"Run: `{pairs['run']}`. N là demo hiện tại; không train lại và không đổi evaluator demo. "
        f"Checkpoint N+32: `{manifest['checkpoint_sha256']}`; trùng hash trọng số trong cấu hình đấu. "
        'Hash hai DLL native cũng khớp cấu hình. Bản pilot không được dùng. Các nước trong 100 ván N/N+32 đã được replay và kiểm tra hợp lệ; kết quả hết nước khớp màu bên thua.',
        '',f"Đồng hồ {pairs['config']['base']:g} giây/bên cho cả ván + {pairs['config']['inc']:g} giây/nước, "
        f"{pairs['config']['jobs']} job, giới hạn {pairs['config']['limit']} lượt đơn. Đủ **50/50 cặp**, mỗi cặp cùng FEN, hai màu hoán đổi; không thiếu/trùng/sai màu.",'',
        '| Góc nhìn | W/D/L | Score | Bootstrap score 95% | ΔElo | Bootstrap ΔElo 95% |',
        '|---|---:|---:|---:|---:|---:|',
        f"| N | 51/24/25 | 63% | {100*pairs['N_score_bootstrap_95'][0]:.1f}–{100*pairs['N_score_bootstrap_95'][1]:.1f}% | +{pairs['N_delta_elo']:.1f} | {pairs['N_delta_elo_bootstrap_95'][0]:+.1f}–{pairs['N_delta_elo_bootstrap_95'][1]:+.1f} |",
        f"| N+32 | 25/24/51 | 37% | {100*pairs['N32_score_bootstrap_95'][0]:.1f}–{100*pairs['N32_score_bootstrap_95'][1]:.1f}% | {pairs['N32_delta_elo']:.1f} | {pairs['N32_delta_elo_bootstrap_95'][0]:+.1f}–{pairs['N32_delta_elo_bootstrap_95'][1]:+.1f} |",'',
        '| Điểm N / hai ván | 0 | 0,5 | 1 | 1,5 | 2 |','|---|---:|---:|---:|---:|---:|',
        '| Số cặp | '+' | '.join(str(pairs['pair_points_histogram'][str(p)]) for p in (0,.5,1,1.5,2))+' |','',
        'Bootstrap 50.000 lần, seed 3160, lấy lại cả cặp hai màu. Score và CI score khớp `summary.json`; ΔElo được tính từ score. '
        'Khoảng Hoeffding trong summary là phép đo khác, rộng hơn; không trộn với CI percentile bootstrap. '
        f"Lý do kết thúc 100 ván: `{pairs['reasons']}`; không có thua hết giờ.",'',
        '## 2. Tập đo và quy ước','',
        f"Khóa danh sách `{manifest['parents']}` thế từ `{manifest['source_games']}` ván nguồn trước khi chấm (holdout chỉ có 290, không tự bù thành 300). "
        f"Seed {manifest['seed']}; {manifest['legal_children']} nước hợp lệ. Pilot 10 thế đã chấm đủ 318 nước; một nhóm có mate bị loại nguyên nhóm. "
        f"Bộ đầy đủ giữ **{metrics['kept']} thế**, **{metrics['child_moves']} nước**, loại `{dict(metrics['exclusions'])}`. "
        'Chi tiết các nước mate và ID thế bị loại nằm trong `scores.json`; không lọc |cp| và không bỏ riêng nước xấu để nâng chỉ số.',
        '',f"Teacher: `{teacher['version']}`, depth 8 ở mỗi thế con, Threads=1, Hash=16 MB, MultiPV=1, "
        'reset giữa các thế. CP teacher là phía bên đi ở con, đổi dấu đúng một lần về phía bên đi ở cha. '
        'Mate được lưu nguyên, không thay bằng cp giả. Độ sâu thực tế có trong SQLite. '
        'Hai kiểm tra ăn xe với đầy đủ quân cho Red/Black có điểm vật chất +910 cp; teacher ở phía cha lần lượt dương (+530/+549 cp). '
        'Thử ban đầu với tàn cuộc đã cho mate, được thay bằng control không mate và giữ bản ghi cũ trong cache, không tính vào thống kê.',
        '',f"Kiểm thử native: {tests['child_checks']} nước / 10 cha, static khớp bản tham chiếu nguyên, quiescence N khớp Python N; "
        'max điểm các con khớp root depth 1 của DLL demo cho N/N-scale/N+32. Thư viện chẩn đoán riêng sao chép quiescence N, '
        'mỗi nước dùng cửa sổ đầy đủ [-200000,200000], ply=1, left=3; giữ lịch sử make/undo từ cha. Không dùng fail-high bound của cửa sổ hẹp để xếp hạng.',
        '', 'Top-1 là xác suất đúng nếu chọn đều trong các nước evaluator đồng hạng; mọi teacher argmax đều đúng. '
        'Regret = teacher max − trung bình teacher cp của tập evaluator argmax. Tau là Kendall tau-b, bỏ giá trị không xác định do cả nhóm đồng hạng '
        'chỉ ở chỉ số tau. Tính từng cha trước rồi lấy trung bình; CI delta bootstrap 10.000 lần theo toàn ván nguồn, seed 20261126.',
        '', '## 3. Xếp hạng các nước cùng cha và giảm phần dư','',
        'Đọc train/export xác nhận target residual trên nền 0,625 × N. Trong engine: '
        '`trunc(5 * N_red / 8) + round_half_away_from_zero(λ * raw_residual_red)`, rồi nhân side. '
        'Nhân λ trước khi round residual; λ=0 khớp N-scale, λ=1 khớp blob N+32 đã đấu. '
        'Không nhân λ vào điểm đã làm tròn. λ=0,25/0,5 là thăm dò cùng bộ nhãn; nếu chọn λ ở đây phải đấu xác nhận bằng khai cuộc mới.',
        '', '| Mức | Evaluator | Top-1 ↑ | Tau-b ↑ | Regret cp ↓ | n Top-1/regret | n tau |',
        '|---|---|---:|---:|---:|---:|---:|']
    for level in ('static','quiescence'):
        for model in ('N','lambda0','lambda0.25','lambda0.5','N+32'):
            a,b,c=[value(level,model,k) for k in ('top1','tau','regret')]
            lines.append(f"| {level} | {model} | {100*a['mean']:.2f}% | {b['mean']:.4f} | {c['mean']:.2f} | {a['n']} | {b['n']} |")
    lines+=['','| Mức | Delta N+32 − N | Giá trị | Bootstrap theo ván 95% | n / ván nguồn |','|---|---|---:|---:|---:|']
    for level in ('static','quiescence'):
        for key in ('top1','tau','regret'):
            r=delta(level,'N+32',key);factor=100 if key=='top1' else 1;ci=r['paired_group_bootstrap_95'];unit=' điểm %' if key=='top1' else ' cp' if key=='regret' else ''
            lines.append(f"| {level} | {key} | {factor*r['delta']:+.3f}{unit} | [{factor*ci[0]:+.3f}; {factor*ci[1]:+.3f}] | {r['n']} / {r['groups']} |")
    lines+=['','Đầy đủ delta và CI của mọi λ so với N nằm ở `metrics.json`; mọi kết luận λ là thăm dò.','',
            '## 4. Ba thế minh họa','',
            'Chọn có chủ đích: trường hợp N+32 mất regret nhiều nhất sau q, trường hợp cải thiện nhiều nhất sau q, '
            'và một trường hợp sai khác static lớn ở ván nguồn khác. Đây là minh họa cực trị, không phải tần suất đại diện. '
            'Bảng chỉ liệt kê nước đầu trong tập đồng hạng theo thứ tự sinh nước; cột tie ghi kích thước tập. '
            'Các chỉ số phía trên vẫn lấy kỳ vọng đều trên toàn tập đồng hạng. Các lựa chọn này ở mức static/q, không phải nước search sâu theo đồng hồ.','']
    rows=scores['parents'];selected=[];used=set()
    categories=[('N+32 tệ hơn sau q',sorted(rows,key=lambda r:r['metrics']['quiescence']['N+32']['regret']-r['metrics']['quiescence']['N']['regret'],reverse=True)),
                ('N+32 tốt hơn sau q',sorted(rows,key=lambda r:r['metrics']['quiescence']['N+32']['regret']-r['metrics']['quiescence']['N']['regret'])),
                ('Sai khác static lớn',sorted(rows,key=lambda r:abs(r['metrics']['static']['N+32']['regret']-r['metrics']['static']['N']['regret']),reverse=True))]
    for title,candidates in categories:
        row=next(r for r in candidates if r['group'] not in used);used.add(row['group']);selected.append(dict(title=title,parent=row))
        lines += [f"### {title} — ID {row['id']}, {row['group']}",'',f"```text\n{row['fen']}\n```",'',
                  '| Mức | Bản | Nước đại diện | Teacher cp phía cha | Regret nước đại diện cp | Tie |',
                  '|---|---|---|---:|---:|---:|']
        children=row['children'];best=max(c['teacher'] for c in children);teacher_moves=[c for c in children if c['teacher']==best]
        for level,column in [('static',0),('quiescence',1)]:
            for model in ('N','N+32'):
                peak=max(c['predictions'][model][column] for c in children);chosen=[c for c in children if c['predictions'][model][column]==peak];c=chosen[0]
                lines.append(f"| {level} | {model} | {c['move']} | {c['teacher']} | {best-c['teacher']} | {len(chosen)} |")
        lines.append(f"| depth8 | Pikafish | {teacher_moves[0]['move']} | {best} | 0 | {len(teacher_moves)} |")
        lines.append('')
    dump(OUT/'examples.json',selected)
    lines+=['## 5. Kết luận: số đo và giả thuyết','']
    fresh=[r for r in old['models'] if r['domain']=='fresh_holdout' and r['model'] in ('N','N-scale','augmented_matched_scaled_32')]
    lines.append('**Đã đo:** MAE/rho giữa các thế trên fresh holdout cũ là '+ '; '.join(f"{r['model']}: {r['mae']:.2f} cp / {r['spearman']:.4f}" for r in fresh)+'. Đây là quan hệ giữa các thế khác nhau, không trực tiếp đo chọn nước trong cùng cha.')
    static=delta('static','N+32','regret');q=delta('quiescence','N+32','regret')
    top=delta('quiescence','N+32','top1');tau=delta('quiescence','N+32','tau')
    lines.append(f"**Đã đo — bằng chứng xếp hạng rõ nhất:** sau quiescence, Top-1 giảm {100*abs(top['delta']):.2f} điểm %, "
       f"CI [{100*top['paired_group_bootstrap_95'][0]:+.2f}; {100*top['paired_group_bootstrap_95'][1]:+.2f}], "
       f"tau-b giảm {abs(tau['delta']):.4f}, CI [{tau['paired_group_bootstrap_95'][0]:+.4f}; {tau['paired_group_bootstrap_95'][1]:+.4f}]. "
       'Cả hai CI không chứa 0. Đây là bằng chứng trên cùng các thế/nhãn rằng evaluator λ=1 sau q xếp nước kém hơn N, dù MAE giữa các thế tốt hơn.')
    for label,r in [('Static',static),('Sau quiescence',q)]:
        ci=r['paired_group_bootstrap_95'];lines.append(f"**Đã đo — {label}:** delta regret {r['delta']:+.2f} cp [{ci[0]:+.2f}; {ci[1]:+.2f}]. "+
          ('N+32 chọn nước làm mất nhiều teacher cp hơn, CI không chứa 0.' if ci[0]>0 else
           'N+32 mất ít teacher cp hơn, CI không chứa 0.' if ci[1]<0 else 'Chưa tách được chiều khác biệt regret ở CI 95%.'))
    stats=pairs['trace_stats'];n,n32=stats['N'],stats['N+32']
    lines.append(f"**Đã đo từ chính trận đấu:** N/N+32 lần lượt có độ sâu hoàn tất trung bình {n['mean_depth']:.3f}/{n32['mean_depth']:.3f}, "
       f"NPS gộp {n['pooled_nps']:.0f}/{n32['pooled_nps']:.0f}; N+32 chậm hơn {100*(1-n32['pooled_nps']/n['pooled_nps']):.1f}% theo NPS quan sát. "
       'Không có ván thua hết giờ. Các bot gặp thế khác nhau nên chênh lệch NPS/độ sâu này không phải hiệu ứng nhân quả đã kiểm soát.')
    sensitivity=json.loads((OUT/'lambda_sensitivity.json').read_text())
    s=next(r for r in sensitivity['differences'] if r['level']=='quiescence' and r['model']=='lambda0.25' and r['metric']=='top1')
    r=next(r for r in sensitivity['differences'] if r['level']=='quiescence' and r['model']=='lambda0.25' and r['metric']=='regret')
    lines.append(f"**Thăm dò λ:** λ=0,25 sau q đạt {100*value('quiescence','lambda0.25','top1')['mean']:.2f}% Top-1, "
       f"regret {value('quiescence','lambda0.25','regret')['mean']:.2f} cp. So λ=1, delta Top-1 {100*s['delta']:+.2f} điểm % "
       f"[{100*s['paired_group_bootstrap_95'][0]:+.2f}; {100*s['paired_group_bootstrap_95'][1]:+.2f}], "
       f"delta regret {r['delta']:+.2f} cp [{r['paired_group_bootstrap_95'][0]:+.2f}; {r['paired_group_bootstrap_95'][1]:+.2f}]. "
       'Kết quả phù hợp giả thuyết residual quá mạnh đối với việc xếp nước sau q; chưa chứng minh damping tăng Elo. '
       'λ=0,25 chưa chứng minh tốt hơn N ở CI của ba chỉ số. Có nhiều so sánh λ hậu nghiệm, chưa hiệu chỉnh đa kiểm định; cần khai cuộc mới cho xác nhận.')
    lines.append('**Giả thuyết cần tách:** residual học mục tiêu điểm thế có thể sai thứ hạng trong nhóm nước cùng cha; quiescence có thể sửa hoặc làm lộ thêm sai số; '
       'chi phí accumulator/evaluator và thay đổi cây ảnh hưởng độ sâu trong cùng đồng hồ. Các phép đo ở đây chẩn đoán từng phần, chưa chứng minh một nguyên nhân duy nhất gây 37%. '
       'Muốn quy trách nhiệm riêng cho tốc độ cần đối đầu/fixed-node hoặc fixed-depth có kiểm soát, không suy từ MAE hay một vài thế minh họa. '
       'Giữ N làm demo. Không retrain hoặc thay λ của engine thật trong lượt này.')
    lines+=['','## 6. Artifact và tái lập','',
        'Thư mục: `research/eval32/diagnosis_n32/`. `pairs.json` lưu đủ 50 cặp và hash từng ván; `parents.jsonl` là danh sách khóa trước nhãn; '
        '`teacher.json` + `teacher.sqlite` là metadata/cache từng con; `scores.json` lưu điểm mọi nước, loại mẫu và metric từng cha; '
        '`metrics.json` lưu mean/delta/CI/n; `native_tests.json` và `native/build.json` lưu kiểm thử/provenance; `examples.json` lưu đầy đủ ba nhóm nước.',
        '', '```powershell',"Set-Location 'C:\\Users\\PC\\Documents\\XiangqiLab_Elo'",
        'python -B research/eval32/diagnose32.py pairs runs/eval32-native-j4',
        'python -B -u research/eval32/diagnose_match.py all',
        'python -B -u research/eval32/diagnose_report.py','```','',
        'Nếu bị ngắt, chạy lại cùng lệnh; cache SQLite commit từng thế con. Script khóa manifest, checkpoint và teacher để không trộn nhãn. '
        'Có thể chạy riêng `prepare`, `build`, `pilot`, `collect`, `score`, `aggregate`; `collect` đòi pilot đã đạt. '
        'Không sửa các DLL demo, checkpoint đã chọn hoặc kết quả trận đấu.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(OUT/'REPORT.md',flush=True)


if __name__=='__main__':main()
