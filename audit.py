from pathlib import Path
import json,re,sys,statistics
for name in sys.argv[1:]:
    folder=Path(name)
    runs=[json.loads(l) for l in (folder/'runs.jsonl').read_text().splitlines()]
    traces=[]
    data={}
    for f in sorted((folder/'trace').glob('cache*.jsonl')):
        lines=[json.loads(l) for l in f.read_text().splitlines()]
        sched=[a for a in lines if a['kind']=='scheduler']
        if not sched: continue
        rank=sched[-1]['rank']
        traces.append([(a['input_lengths'],a['restore_positions']) for a in sched if a['request_ids']])
        data[rank]={k:max(a[k] for a in sched) for k in ['host_hits','host_misses','idle_session_reclaims','host_evictions','device_active_blocks']}
        for d in ('d2h','h2d'):
            data[rank][d]=sum(a['payload_bytes'] for a in lines if a.get('direction')==d)
        data[rank]['reserved']=sum(a['allocated_bytes'] for a in lines if a['kind']=='host_allocation')
    data['ranks_match']=len(traces)==2 and traces[0]==traces[1]
    for r in runs:
        if r['idx']<0: continue
        assert len(r['rows'])==4*r['n']
        assert len({(a['i'],a['t']) for a in r['rows']})==len(r['rows'])
        for a in r['rows']:
            assert len(a['output'])==8
            if a['t']:
                old=next(b for b in r['rows'] if b['i']==a['i'] and b['t']==a['t']-1)
                prev=old['full']+old['output']
                assert a['full'][:len(prev)]==prev
            key=str(r['n'])+r['mode'] if r['idx']<2 else 'stress'
            count=data.setdefault(key,[0,0])
            num=re.search(r'[0-9]+',a['text'])
            target=a['i']*100+a['t'] if a['t'] else a['i']
            count[0]+=int(num is not None and int(num.group())==target)
            count[1]+=1
    samples=[json.loads(l) for l in (folder/'resources.jsonl').read_text().splitlines()]
    stress=[r for r in runs if r['idx']>=2]
    if stress:
        ss=[s['rss']/2**30 for s in samples if stress[0]['start']<=s['at']<=stress[-1]['end']]
        if ss:data['stress_rss']=[round(z,3) for z in [ss[0],max(ss),ss[-1]]]
    (folder/'audit.json').write_text(json.dumps(data,indent=2))
    print(name,data)
