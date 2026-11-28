"""Vietnamese report: only populate measurements actually present on disk."""
import collections
import html
import json
import math
from pathlib import Path
from common import *


def read(path):
    return json.loads(path.read_text(encoding='utf8')) if path.exists() else None


def relative_elo(p):
    if p<=0:return '-∞'
    if p>=1:return '+∞'
    return f'{400*math.log10(p/(1-p)):+.1f}'


def arena_summary(path):
    config=read(path/'config.json')
    if not config:return None
    games=[read(p) for p in sorted(path.glob('game-*.json'))]
    result=[]
    for left,right in config['matches']:
        groups=collections.defaultdict(list)
        for g in games:
            if {g['red'],g['black']}=={left,right}:groups[g['fen']].append(g)
        points=[];wdl=[0,0,0];time_losses={left:0,right:0}
        for pair in groups.values():
            if len(pair)!=2 or {g['red'] for g in pair}!={left,right}:continue
            values=[]
            for g in pair:
                value={'1-0':1.,'0-1':0.,'1/2-1/2':.5}[g['result']]
                if g['red']!=left:value=1-value
                wdl[{1.:0,.5:1,0.:2}[value]]+=1;values.append(value)
                if g['reason']=='time':
                    loser=g['black'] if g['result']=='1-0' else g['red'];time_losses[loser]+=1
            points.append(sum(values)/2)
        if not points:
            result.append(dict(left=left,right=right,pairs=0,pending=True));continue
        p=float(np.mean(points));radius=math.sqrt(math.log(40)/(2*len(points)))
        lo=max(0.,p-radius);hi=min(1.,p+radius)
        # Report bootstrap as exploratory; Hoeffding remains the conservative bound,
        # including all-draw/all-win samples where bootstrap would collapse.
        rng=np.random.default_rng(20261126);x=np.array(points)
        bootstrap=np.mean(x[rng.integers(0,len(x),(10000,len(x)))],1)
        result.append(dict(left=left,right=right,pairs=len(points),wdl=wdl,score=p,
                           delta_elo=relative_elo(p),score_interval_95=[lo,hi],
                           elo_interval_95=[relative_elo(lo),relative_elo(hi)],
                           paired_bootstrap_score_95=np.quantile(bootstrap,[.025,.975]).tolist(),
                           time_losses=time_losses,conclusion='chưa phân biệt được' if lo<=.5<=hi else
                           (left+' tốt hơn trong cấu hình đo' if lo>.5 else right+' tốt hơn trong cấu hình đo')))
    payload=dict(config=config,finished_games=len(games),planned_games=2*len(config['openings'])*len(config['matches']),matchups=result)
    dump(path/'summary.json',payload)
    return payload


def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--arena-out',type=Path,default=ROOT/'runs/eval32-native');a=p.parse_args()
    pilot=read(OUT/'pilot_reproduction.json');offline=read(OUT/'offline_metrics.json')
    data=read(OUT/'data_plan.json');audit=read(OUT/'arena_audit.json')
    bench=read(OUT/'native_benchmark.json');verify=read(OUT/'native_verification.json')
    selected=read(ROOT/'research/eval32/selected/metadata.json');arena=arena_summary(a.arena_out)
    rows=[]
    if offline:
        for r in offline['models']:
            ci=r.get('bootstrap_95',{}).get('mae')
            rows.append([r['model'],r['domain'],r['n'],r.get('groups',''),f"{r['mae']:.3f}",
                         f"{r['spearman']:.6f}" if r['spearman'] is not None else '—',
                         f"{100*r['sign_50_400']:.1f}% ({r['sign_50_400_n']})" if r['sign_50_400'] is not None else '—',
                         f'{ci[0]:.2f} … {ci[1]:.2f}' if ci else '—'])
    elif pilot:
        for name,r in pilot['validation'].items():
            ci=r['bootstrap_95']['mae']
            rows.append([name,'pilot / validation cũ',r['n'],r['groups'],f"{r['mae']:.3f}",f"{r['spearman']:.6f}",
                         f"{100*r['sign_50_400']:.1f}% ({r['sign_50_400_n']})",f'{ci[0]:.2f} … {ci[1]:.2f}'])
    else:rows=[['Chưa chạy']+['—']*7]
    def table(headers,values):
        return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in values)+'</table></div>'
    table1=table(['Mô hình','Tập đo','Mẫu','Group','MAE cp','Spearman','Đúng dấu 50–400 (n)','Bootstrap MAE 95%'],rows)
    native_rows=[]
    if bench:
        for r in bench['measurements']:
            native_rows.append([r['mode'],r['kind'],f"{r['median_ns']:.1f} ns" if 'median_ns' in r else f"{r['median_seconds']:.4f} s",
                                r.get('median_nodes','—'),f"{r['median_nps']:.0f}" if 'median_nps' in r else '—',
                                f"{r['median_depth']:.2f}" if 'median_depth' in r else '—'])
    else:native_rows=[['Chưa chạy benchmark native']+['—']*5]
    table2=table(['Evaluator','Phép đo','Median 3 lần','Nút','NPS','Độ sâu TB'],native_rows)
    arena_rows=[]
    if arena:
        for r in arena['matchups']:
            if r.get('pending'):arena_rows.append([r['left']+' / '+r['right'],'0','—','—','—','—','—','chưa chạy']);continue
            arena_rows.append([r['left']+' / '+r['right'],r['pairs'],'/'.join(map(str,r['wdl'])),f"{100*r['score']:.1f}%",
                               r['delta_elo'],' … '.join(r['elo_interval_95']),str(r['time_losses']),r['conclusion']])
    else:arena_rows=[[f'N / {v}','0','—','—','—','—','—','chưa chạy'] for v in ('N-scale','N+32')]
    table3=table(['Đối đầu (bản trái)','Cặp đủ 2 màu','W/D/L','Score','ΔElo','Khoảng Elo 95%','Thua hết giờ','Kết luận'],arena_rows)
    conclusion='Chưa có đủ kết quả arena: giữ N làm mặc định demo cho đến khi hoàn tất đối chứng.'
    if arena and arena['finished_games']==arena['planned_games']:
        neural=next(r for r in arena['matchups'] if r['right']=='N+32')
        if neural.get('score_interval_95',[0,1])[1]<.5:
            conclusion='N+32 thắng N với khoảng bảo thủ vượt 50% theo góc nhìn N+32: có cơ sở thử N+32 trong demo. Giữ N làm đối chứng và lưu checkpoint.'
        else:conclusion='Giữ N làm mặc định demo: đối đầu chưa chứng minh N+32 mạnh hơn. Nếu offline tốt nhưng search chậm, tối ưu native trước. Chỉ chọn thêm dữ liệu hay học so sánh nước sau khi đọc cùng kết quả holdout và arena.'
        if offline and 'paired_differences' in offline:
            augmentation=next(r for r in offline['paired_differences'] if r['domain']=='fresh_holdout')
            ci=augmentation['paired_group_bootstrap_95']
            if ci['mae'][1]<0 and ci['spearman'][0]>0:
                conclusion+=' Thí nghiệm tiếp theo: thêm dữ liệu từ nguồn khai cuộc độc lập, vì đối chứng cùng teacher cho tín hiệu cải thiện MAE và thứ hạng trên holdout.'
            elif neural.get('score_interval_95',[0,1])[0]>.5:
                conclusion+=' Thí nghiệm tiếp theo: học so sánh hai nước trên dữ liệu train riêng; evaluator hiện chưa chuyển chất lượng offline thành sức chơi tốt hơn, và N+32 có bằng chứng thua N ở cấu hình đo. Cần kiểm soát chi phí search khi so loss.'
            else:
                conclusion+=' Thí nghiệm tiếp theo: thêm dữ liệu độc lập và tăng số cặp đấu để giảm bất định; chưa có bằng chứng đủ rõ để ưu tiên đổi sang loss so sánh hai nước.'
    split_audits={path.stem:read(path) for path in OUT.glob('split_audit_*.json')}
    checked=read(OUT/'native_verification_checked.json')
    provenance=html.escape(json.dumps(dict(data=data,legacy_arena_audit=audit,split_audits=split_audits,
                          paired_offline_differences=offline.get('paired_differences') if offline else None,selected=selected,
                          native_verification=verify,native_verification_checked=checked),ensure_ascii=False,indent=2))
    root_text=str(ROOT)
    document=f'''<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>XiangqiLab · Thí nghiệm evaluator 32 chiều</title><style>
body{{font:16px system-ui,sans-serif;background:#faf8f3;color:#243831;max-width:1400px;margin:auto;padding:25px}}
table{{border-collapse:collapse;width:100%;background:white}}td,th{{border-bottom:1px solid #d8dfd8;padding:8px;text-align:left}}
.scroll{{overflow:auto}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#edf0e9;padding:16px}}small{{color:#526359}}
</style><h1>Thí nghiệm evaluator cờ tướng 32 chiều</h1>
<p><strong>{html.escape(conclusion)}</strong></p>
<p>Các ô “chưa chạy” không phải số đo. Báo cáo chỉ đọc artifact có thật. Mạng 32 chiều là evaluator phần dư;
move ordering, PVS, TT, quiescence và cách phân bổ thời gian được giữ nguyên.</p>
<h2>1. Chất lượng offline và dữ liệu</h2>{table1}
<p>MAE và Spearman dùng điểm từ phía Đỏ. Điểm nhãn teacher theo bên đến lượt được nhân với side đúng một lần.
Vùng dấu chỉ gồm 50 ≤ |cp| ≤ 400; teacher 0 bị loại bởi vùng, dự đoán 0 tính sai. Mate và |cp| &gt; 1500
được giữ trong cache nhưng loại khỏi hồi quy. Bootstrap theo group, có điều kiện trên checkpoint đã khóa;
không bao quát bất định chọn mô hình/seed. File offline_metrics.json lưu riêng đủ ba seed và hai ngân sách 16/32 epoch.</p>
<p>0,625 là đối chứng cố định. Calibration L1 fit riêng trên train rồi khóa, không fit trên test.
Tỷ lệ 78,66% nói về phần mức giảm MAE N→E được đổi thang tái tạo trên validation; không suy ra từng đó tín hiệu E vô ích cho Elo.</p>
<p>Pilot tái lập bằng blob cung cấp. Các đối chứng train mới dùng PyTorch, vì vậy không tuyên bố tái tạo từng bit của optimizer NumPy gốc.
Đối chứng baseline 1 và 0,625 dùng cùng seed, dữ liệu, optimizer và ngân sách. Đối chứng thêm arena sử dụng cùng teacher mới với corpus được gán lại nhãn;
tránh gán lợi ích đổi teacher thành lợi ích thêm dữ liệu. Không dùng mô hình có dữ liệu arena cũ để báo test cũ.</p>
<p>Audit canonical phát hiện 18 thế chung train/validation, 26 train/test và 2 validation/test trong corpus ban đầu.
Pilot là kết quả lịch sử/thăm dò. Các model mới dùng ưu tiên test &gt; validation &gt; train để bỏ thế trùng đối xứng,
và loại trùng trong split trước khi học. Chi tiết số bị loại và số mẫu/ván còn lại nằm trong split audit bên dưới.</p>
<h2>2. Chi phí native trên Windows x64</h2>{table2}
<p>Median của ít nhất ba lượt tuần tự, cùng tập thế validation và CPU. Microbenchmark tách đánh giá lá và push/pop;
benchmark search ghi cả nút vì evaluator khác có thể đổi cây. C cộng toàn bộ điểm viết tay rồi chia 5/8 về 0;
phần dư cộng đúng một lần, round gần nhất với nửa đơn vị ra xa 0. Hai accumulator int32 giữ giá trị chưa clamp.
Bản checked rebuild oracle tại mọi static_eval, kể cả quiescence. Binary Linux có sẵn là baseline; phần N+32 chỉ được tuyên bố chạy trên nền tảng có log thực tế.</p>
<h2>3. Sức chơi</h2>{table3}
<p>Mỗi matchup 50 khai cuộc mới × đổi màu = 100 ván, hai matchup dùng chung manifest. Đồng hồ 10 giây/mỗi bên cho cả ván +0,1 giây/nước,
{arena['config']['jobs'] if arena else 1} job đấu, giới hạn 160 lượt đi đơn. Khai cuộc mới không trùng canonical với corpus hoặc 500 ván cũ và nguồn ván tách khỏi holdout offline.
W/D/L chỉ cộng cặp đủ hai màu; thua hết giờ ghi riêng. ΔElo = 400 log10(score/(1-score)), tương đối với đối thủ trên dòng.
Khoảng chính dùng Hoeffding theo cặp; paired bootstrap ghi bổ sung trong summary.json. Khoảng chứa 50% ⇒ “chưa phân biệt được”,
không đồng nghĩa hai evaluator tương đương. Không suy ra Elo người chơi.</p>
<h2>Lệnh Windows</h2><pre>cd /d "{html.escape(root_text)}"
python -B -u research/eval32/experiment.py all
python -B -u research/eval32/experiment.py arena
python -B -u research/eval32/experiment.py report
python ladder_live.py --bot N --ms 500
python ladder_live.py --bot N+32 --ms 500</pre>
<p>PowerShell dùng <code>Set-Location</code> thay cho <code>cd /d</code>. Đóng terminal/VS Code rồi chạy lại cùng lệnh để tiếp tục.
Log tại research/eval32/results/logs; checkpoint optimizer/RNG theo từng epoch; game JSON lưu sau mỗi ván.</p>
<details><summary>Phân bố dữ liệu, provenance, checkpoint và kiểm thử</summary><pre>{provenance}</pre></details>
<p><a href="https://github.com/official-pikafish/Pikafish/releases/tag/Pikafish-2026-09-06">Nguồn teacher mới: bản phát hành Pikafish chính thức</a>.</p></html>'''
    path=OUT/'report.html';path.write_text(document,encoding='utf8');print(path,flush=True)

if __name__=='__main__':main()
