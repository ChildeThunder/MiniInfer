"""Run the original streaming benchmark and an explicitly preloaded pair, without Nsight."""
from statistics import median
from pathlib import Path
import subprocess

b, old = Path('build/day32_order3'), Path('build/day32')
engine = 'models/resnet18_dynamic.engine'
samples = {1:'data/input.bin', 16:'build/day32_intro/ab16.bin'}
sums = {}

def run(test, n, mode):
    if test == 'ready':
        args=[b/f'ready_{mode}',engine,samples[n],'24','96']
    else:
        path = b if mode=='new' else old
        args=[path/'mini_infer_async_bench',engine,samples[n],'2','64','256']
    out=subprocess.check_output(args,text=True,timeout=45).strip()
    fields=dict(token.split('=',1) for token in out.split())
    assert int(fields['n'])==n
    if test=='ready':
        assert fields['verified']=='1' and int(fields['pairs'])==96
        return float(fields['ms_per_pair'])
    assert int(fields['count'])==256 and fields['checksum']==sums.setdefault(n,fields['checksum'])
    return float(fields['images_s'])

for test,unit in [('ready','ms/pair'),('flow','images/s')]:
    rates={n:{'old':[],'new':[]} for n in samples}
    for index,first in enumerate(('old','new','new','old'),1):
        for n in ([1,16] if index%2 else [16,1]):
            for mode in (first, 'old' if first=='new' else 'new'):
                result=run(test,n,mode)
                print(test,unit, 'N',n, 'round',index, mode,result,flush=True)
                rates[n][mode].append(result)
    for n,series in rates.items():
        a,c=series['old'],series['new']
        wins=sum(y<x if test=='ready' else y>x for x,y in zip(a,c))
        print(test,'median',unit, 'N', n,f'{median(a):.4f} -> {median(c):.4f}',
              f'{median(c)/median(a)-1:+.2%} faster={wins}/{len(a)}',flush=True)
