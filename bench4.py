"""Run from the TokenSpeed checkout with the HW3 Python paths."""
import json, time, os, sys, threading, subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter as now
import psutil

def monitor(stop, folder):
    proc=psutil.Process()
    with open(folder/'resources.jsonl','w') as f:
        while not stop.is_set():
            cpu=rss=0
            for p in [proc]+proc.children(recursive=True):
                try:
                    t=p.cpu_times()
                    cpu+=t.user+t.system
                    rss+=p.memory_info().rss
                except psutil.Error: pass
            smi=subprocess.run(['npu-smi','info'],capture_output=True,text=True)
            print(json.dumps(dict(at=now(),cpu=cpu,rss=rss,smi=smi.stdout)),file=f,flush=True)
            stop.wait(1)

def main():
    size,out=sys.argv[1:3]
    probe=size in ('9','27') or '--quality' in sys.argv
    folder=Path(out)
    folder.mkdir()
    os.environ['TOKENSPEED_CACHE_TRACE_DIR']=str(folder.resolve()/'trace')
    from transformers import AutoTokenizer
    from tokenspeed.runtime.entrypoints.engine import Engine
    from tokenspeed.runtime.utils.server_args import prepare_server_args
    from benchmarks.course_project.core import build_serve_command
    from scripts.run_session_kv import _engine_cli_args
    cfg=json.loads(Path('configs/homework3/qwen35_4b_tp2.yaml').read_text())
    path='models/Qwen3.5-'+size+'B'
    assert Path(path).is_dir()
    cfg.update(model_id='Qwen/Qwen3.5-'+size+'B',served_model_name='qwen35-'+size+'b',
               local_model_path=path,model_revision='local',max_num_seqs=1 if probe else 2,
               memory_utilization=0.8 if size=='27' else 0.4,
               max_total_tokens=2048 if probe else 4096,prometheus_port=39851,tokenspeed_metrics_port=39852)
    cli=_engine_cli_args(build_serve_command(cfg,host='127.0.0.1',port=39850))
    cli+=['--kvstore-io-backend','direct','--kvstore-ratio','2']
    (folder/'args.json').write_text(json.dumps(cli))
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    params=dict(temperature=0.,max_new_tokens=8,ignore_eos=True)
    with Engine(server_args=prepare_server_args(cli)) as engine, open(folder/'runs.jsonl','w') as f:
        stop=threading.Event()
        watcher=threading.Thread(target=monitor,args=(stop,folder),daemon=True)
        watcher.start()
        def run(n,mode,idx):
            rows=[]
            def session(i):
                sid=engine.open_session() if 'S' in mode else None
                history=[]
                try:
                    for turn in range(4):
                        ts=now()
                        if turn:
                            time.sleep(.1)
                            suffix=tok.encode(f'\nTool lookup({i},{turn}) returned {100*i+turn}. Repeat that number. Answer:')
                        else:
                            seed=tok.encode(f'Agent {i}. Keep this record for the next query. ')
                            suffix=(seed*100)[:768]+tok.encode(' Return your agent number. Answer:')
                        full=history+suffix
                        ready=now()
                        output=[]
                        ticks=[]
                        for part in engine.generate(input_ids=suffix if sid else full,session_id=sid,
                                                    sampling_params=params,stream=True):
                            ids=part['output_ids']
                            if ids: ticks.append([now(),len(ids)])
                            output.extend(ids)
                        end=now()
                        assert len(output)==8,(ticks,output)
                        rows.append(dict(i=i,t=turn,ready=ready,end=end,tool=ready-ts if turn else 0,
                                         ticks=ticks,full=full,output=output,text=tok.decode(output)))
                        history=full+output
                    return now()
                finally:
                    if sid: engine.close_session(sid)
            with ThreadPoolExecutor(n if 'P' in mode else 1) as pool:
                start=now()
                ends=list(pool.map(session,range(n)))
            rec=dict(start=start,end=now(),ends=ends,rows=rows,n=n,mode=mode,idx=idx)
            print(json.dumps(rec),file=f,flush=True)
            print(n,mode,idx,round(rec['end']-start,3),flush=True)
        try:
            if probe:
                from quality4 import check
                return check(engine,tok,folder)
            run(1,'B',-1)
            for n in [1,4]:
                modes=['B','S'] if n==1 else ['B','S','P','SP']
                for j in range(2):
                    for m in modes[::1 if not j else -1]: run(n,m,j)
            # Stability plan: at least 60 seconds and 64 requests, finish whole waves.
            start=now()
            k=0
            while k<4 or now()-start<60:
                run(4,'SP',k+2)
                k+=1
        finally:
            stop.set()
            watcher.join(10)

if __name__=='__main__': main()
