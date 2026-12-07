"""Audit paired full-call trials and display *all* median regressions."""
import argparse,json,statistics
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('json',type=Path);args=p.parse_args();d=json.loads(args.json.read_text());assert d['complete']; rows=d['cases']; assert len(rows)==len(set(r['name'] for r in rows))==52
    for r in rows:
        t=r['trials'];assert len(t)==6 and len(r['warmups'])==2 and len({x['seed'] for x in t})==6 and sum(x['order'][0]=='r4' for x in t)==3
        ms={m:statistics.median(x['latency_ns'][m] for x in t)/1e6 for m in ['r3','r4']};assert ms==r['median_ms'];r['wins']=sum(x['latency_ns']['r4']<x['latency_ns']['r3'] for x in t)
    for name,group in [('original',rows[:45]),('mask',rows[45:49]),('new-shapes',rows[49:]),('all',rows)]:print(name,len(group),sum(r['speedup']>1 for r in group),round(statistics.geometric_mean(r['speedup'] for r in group),4))
    print('All R4 slower medians:')
    for r in sorted(rows,key=lambda r:r['speedup']):
        if r['speedup']<1: print(r['name'],round(r['speedup'],4),r['wins'],'/6')
    for r in rows:
        if r['name'] in ('wide_d','decode','heads_4x8','shape_short64','stress_width128','heldout_odd') or r in rows[45:]: print(r['name'],r['median_ms'], round(r['speedup'],4),r['wins'],'/6')
    print('max errors', {m:max(t['max_abs'][m] for r in rows for t in r['trials']) for m in ['r3','r4']})
if __name__=='__main__':main()
