"""Make chart inputs by taking the first 3 complete profiles and the fresh C8 profile."""
from pathlib import Path
import json
root=Path(__file__).resolve().parent
for arm in ('baseline','candidate'):
    old=json.loads((root/f'{arm}-agent.json').read_text())
    new=json.loads((root/f'{arm}-c8-agent.json').read_text())
    assert old['metadata']==new['metadata']
    for doc,streams in ((old,[1,2,4,8]),(new,[8])):
        spec=doc['config']['spec']
        assert spec['profile']['streams']==streams
        assert spec['constraints'][0]['count']==(64 if streams==[8] else [8*s for s in streams])
        assert len(doc['benchmarks'])==len(streams)
    def normalized(report):
        spec=json.loads(json.dumps(report['config']['spec']))
        del spec['outputs'],spec['profile']['streams'],spec['constraints'][0]['count']
        return spec
    assert normalized(old)==normalized(new)
    old['benchmarks'][-1]=new['benchmarks'][0]
    (root/f'{arm}-selected.json').write_text(json.dumps(old)+'\n')
