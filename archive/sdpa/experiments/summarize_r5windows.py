"""Summarize complete public R5 measurements; separate stress/special cases from directed tests."""
import argparse,json,statistics
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('report',type=Path);a=p.parse_args();d=json.loads(a.input.read_text());assert d['complete'];rows=d['cases'];assert len(rows)==len(set(r['name'] for r in rows))==52;refs=('v00','qk12_pe_cv','native_batch_r5panels');out=['# R5 可见窗口版同场验收','', 'CPU 0–19、OpenBLAS 20。以下倍率均为对照中位耗时 ÷ R5 中位耗时；大于 1 表示 R5 更快。每轮同一输入，2 轮预热、8 轮正式；统计的是完整 Python 调用。','', '| 组别 | 对照 | 几何平均 | 较快用例数 |','|---|---|---:|---:|'];
    for r in rows:
        t=r['trials'];assert len(t)==8 and len(r['warmups'])==2
        for m in r['median_ms']:
            assert all(sum(x['order'][j]==m for x in t)==2 for j in range(4));assert statistics.median(x['ns'][m] for x in t)/1e6==r['median_ms'][m]
    for group,rr in [('原45例',rows[:45]),('掩码专项4例',rows[45:49]),('新形状3例',rows[49:])]:
        for m in refs:
            ratios=[r['median_ms'][m]/r['median_ms']['native_batch_r5windows'] for r in rr];out.append(f'|{group}|{m}|{statistics.geometric_mean(ratios):.3f}×|{sum(x>1 for x in ratios)}/{len(ratios)}|')
    out+=['','|用例|v00 ms|CV ms|面板版 ms|窗口版 ms|对 CV|对 R5|胜 CV 轮数|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        m=r['median_ms'];base=m['native_batch_r5windows'];wins=sum(t['ns']['native_batch_r5windows']<t['ns']['qk12_pe_cv'] for t in r['trials']);out.append(f"|{r['name']}|"+'|'.join(f'{m[k]:.3f}' for k in (*refs,'native_batch_r5windows'))+f"|{m['qk12_pe_cv']/base:.3f}×|{m['native_batch_r5panels']/base:.3f}×|{wins}/8|")
    out+=['',f"R5 最大绝对误差：{max(t['err']['native_batch_r5windows'] for r in rows for t in r['trials']):.9g}。"]
    with a.report.open('x',encoding='utf8') as f:f.write('\n'.join(out)+'\n')
    print('\n'.join(out[:15]))
if __name__=='__main__':main()
