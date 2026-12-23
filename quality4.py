"""Quality probe with fixed tool replies; forced eviction by one execution slot."""
import json,re,time
def check(engine,tok,folder):
    queries=[]
    for idx in (17,42,63):
        # Keep a distinctive prefix per session and cross a 128-token boundary.
        msgs=[{'role':'user','content':f'Record {idx}. '+('Archive. '*85)+
               f'\nTo read record {idx}, reply only with LOOKUP({idx}).'}]
        prompt=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        queries.append((idx,tok.encode(prompt,add_special_tokens=False)))
    params=dict(temperature=0.,max_new_tokens=12,ignore_eos=False)
    rows=[]
    refs={}
    for use in (False,True):
        sessions=[engine.open_session() for _ in queries] if use else [None]*len(queries)
        histories=[[] for _ in queries]
        try:
            for t in [0,1]:
                for j,(idx,first) in enumerate(queries):
                    value=idx*7+3
                    key=(idx,t)
                    suffix=first if t==0 else tok.encode(
                        f'\n<|im_start|>user\nTool LOOKUP({idx}) returned {value}. Reply only with the returned number.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
                        add_special_tokens=False)
                    full=histories[j]+suffix
                    before=time.perf_counter()
                    result=engine.generate(input_ids=suffix if use else full,sampling_params=params,session_id=sessions[j])
                    elapsed=time.perf_counter()-before
                    out=result['output_ids']
                    assert out
                    text=tok.decode(out,skip_special_tokens=True).strip()
                    expected=str(value) if t else f'LOOKUP({idx})'
                    if not use: refs[key]=(full,out)
                    rows.append(dict(use_session=use,record=idx,turn=t,full=full,output=out,text=text,
                                     expected=expected,correct=text==expected,equal=refs[key]==(full,out),seconds=elapsed))
                    histories[j]=full+out
                    (folder/'quality.json').write_text(json.dumps(rows,ensure_ascii=False,indent=1))
                    print(idx,t,use,repr(text),text==expected,refs[key]==(full,out),flush=True)
        finally:
            for sid in sessions:
                if sid:engine.close_session(sid)
