from collections import Counter, defaultdict
import csv, json, math, re, shutil, sys
from pathlib import Path

root=Path(__file__).resolve().parent
out=root/'evidence'
out.mkdir(exist_ok=True)
rows=[]
specs=[]
for arm,kernel in [('baseline','EmulationMxfp4LinearKernel'),('candidate','AiterW4A16MxFp4LinearKernel')]:
    logfile=root/f'{arm}.log'
    log=""
    for source in (logfile,root/f'{arm}-c8.log'):
        src=source.read_text() if source.exists() else (root/f'{arm}-selection.log').read_text()
        assert f'Using {kernel} for MXFP4 GEMM' in src
        assert 'ROCM_OCTAVE [kv_cache=octave_k3v4]' in src
        if source.exists() or not log:
            log+=src+"\n"
    specfile=root/f'{arm}-selected.json'
    doc=json.loads(specfile.read_text())
    spec=doc['config']['spec']
    specs.append({k:v for k,v in spec.items() if k!='outputs'})
    assert doc['metadata']['guidellm_version']=='0.7.3'
    assert spec['backend']['request_format']=='/v1/chat/completions'
    assert spec['backend']['stream']
    assert spec['seed']['value']==20260715
    data=spec['data'][0]
    assert (data['turns'],data['prompt_tokens'],data['output_tokens'])==(8,2048,512)
    assert f'Using {kernel} for MXFP4 GEMM' in log
    assert 'ROCM_OCTAVE [kv_cache=octave_k3v4]' in log
    assert len(doc['benchmarks'])==4
    for b,n in zip(doc['benchmarks'],(1,2,4,8),strict=True):
        assert b['config']['backend']['model']=='qwen38-mxfp4'
        assert b['config']['strategy']['streams']==n
        r=b['requests']['successful']
        state=b['scheduler_state']
        assert len(r)==8*n==state['created_requests']==state['successful_requests']
        assert not any(state.get(k+'_requests') for k in ('errored','cancelled','pending','processing','queued'))
        assert not b['requests'].get('errored') and not b['requests'].get('incomplete')
        conv=defaultdict(list)
        for req in r:
            assert req['info']['status']=='completed'
            conv[req['info']['conversation_id']].append(req['info']['turn_index'])
            for field in ('request_latency','time_to_first_token_ms','output_tokens_per_second'):
                assert math.isfinite(req[field]) and req[field]>0
        assert len(conv)==n and all(sorted(t)==list(range(8)) for t in conv.values())
        elapsed=max(req['request_end_time'] for req in r)-min(req['request_start_time'] for req in r)
        tokens=sum(req['output_tokens'] for req in r)
        print(arm,n,len(r),Counter(req['output_tokens'] for req in r))
        rows.append((arm,n,len(r),sum(req['prompt_tokens'] for req in r),tokens,round(elapsed,3),round(tokens/elapsed,3),round(sum(req['request_latency'] for req in r)/elapsed,3)))
    for key in ('api_key','authorization','access_token','password'):
        assert not re.search(r'"'+key+r'"\s*:\s*"[^"]+"',specfile.read_text(),re.I)
    shutil.copyfile(specfile,out/specfile.name)
    lines=[line for line in log.splitlines() if any(t in line for t in ('Using octave_k3v4','for MXFP4 GEMM','ROCM_OCTAVE [kv_cache','| '+kernel,'Loaded model','Model loading took'))]
    (out/f'{arm}-selection.log').write_text('\n'.join(lines)+'\n')
assert specs[0]==specs[1], [k for k in specs[0] if specs[0][k]!=specs[1][k]]
with (out/'throughput.csv').open('w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(('arm','streams','successful','prompt_tokens','output_tokens','seconds','aggregate_tok_s','mean_in_flight'))
    w.writerows(rows)
