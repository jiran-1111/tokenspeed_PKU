import json,statistics as st,math,csv,sys,re
from pathlib import Path
def pct(xs):
    if not xs: return ['','']
    return [round(st.median(xs),2),round(sorted(xs)[math.ceil(.95*len(xs))-1],2)]
for name in sys.argv[1:]:
    path=Path(name)
    runs=[json.loads(l) for l in (path/'runs.jsonl').read_text().splitlines()]
    samples=[json.loads(l) for l in (path/'resources.jsonl').read_text().splitlines()]
    ref={}
    groups={}
    for r in runs:
        if r['idx']<0:continue
        key=r['n'],r['mode'] if r['idx']<2 else 'stress'
        groups.setdefault(key,[]).append(r)
        if r['mode']=='B' and r['idx']==0:
            for a in r['rows']:ref[r['n'],a['i'],a['t']]=(a['full'],a['output'])
    with (path/'summary.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('n mode requests mismatch seconds logical_tps submitted_tps out_tps ttft50 ttft95 itl50 itl95 req50 req95 session50 session95 tool_sum_s itl_count samples rss_peak_GiB cpu_cores hbm0_MiB hbm1_MiB core0_mean core1_mean'.split())
        for (n,m),rs in groups.items():
            rows=[a for r in rs for a in r['rows']]
            duration=sum(r['end']-r['start'] for r in rs)
            bad=sum(ref[n,a['i'],a['t']]!=(a['full'],a['output']) for a in rows)
            logical=sum(len(a['full']) for a in rows)
            sub=sum(len(a['full'])-(len(ref[n,a['i'],a['t']-1][0])+8 if a['t'] and ('S' in m or m=='stress') else 0) for a in rows)
            tt=[1000*(a['ticks'][0][0]-a['ready']) for a in rows]
            it=[1000*(y[0]-x[0]) for a in rows if len(a['ticks'])==8 for x,y in zip(a['ticks'],a['ticks'][1:])]
            req=[1000*(a['end']-a['ready']) for a in rows]
            ses=[1000*(t-r['start']) for r in rs for t in r['ends']]
            ss=[s for s in samples if any(r['start']<=s['at']<=r['end'] for r in rs)]
            chips=[re.findall(r'\|\s+\d+\s+\d+\s+\|\s+\S+\s+\|\s+(\d+)\s+\d+\s*/\s*\d+\s+(\d+)\s*/',s['smi']) for s in ss]
            cpu=[(y['cpu']-x['cpu'])/(y['at']-x['at']) for x,y in zip(ss,ss[1:]) if any(r['start']<=x['at']<y['at']<=r['end'] for r in rs)]
            w.writerow([n,m,len(rows),bad,round(duration,3),*[round(z/duration,2) for z in [logical,sub,len(rows)*8]],*pct(tt),*pct(it),*pct(req),*pct(ses),round(sum(a['tool'] for a in rows),3),len(it),len(ss),round(max((s['rss'] for s in ss),default=0)/2**30,3),round(st.mean(cpu),2) if cpu else '',*[max([int(c[i][1]) for c in chips if len(c)>i],default='') for i in range(2)],*[round(st.mean([int(c[i][0]) for c in chips if len(c)>i]),2) if any(len(c)>i for c in chips) else '' for i in range(2)]])
