from pathlib import Path
import csv
root=Path(__file__).resolve().parent
e=root/'evidence'
rows=list(csv.DictReader((e/'throughput.csv').open()))
table=(root/'table.md').read_text()
aggs='''| Streams | Turns per arm | Aggregate output tok/s, emulation → AITER | Ratio | Mean in flight, emulation → AITER | Input tokens, emulation → AITER |
|---:|---:|---:|---:|---:|---:|
'''
for a,b in zip(rows[:4],rows[4:],strict=True):
    assert a['streams']==b['streams'] and a['successful']==b['successful']
    ra,rb=float(a['aggregate_tok_s']),float(b['aggregate_tok_s'])
    aggs+=f"| {a['streams']} | {a['successful']} | {ra:.2f} → {rb:.2f} | {rb/ra:.2f}× | {float(a['mean_in_flight']):.2f} → {float(b['mean_in_flight']):.2f} | {int(a['prompt_tokens']):,} → {int(b['prompt_tokens']):,} |\n"
(root/'aggregate.md').write_text(aggs)
print(aggs)
