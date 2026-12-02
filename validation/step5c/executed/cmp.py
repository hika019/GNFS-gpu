import re,sys,hashlib
from pathlib import Path
def cert(d):
    h=hashlib.sha256()
    for s in sorted(Path(d).glob('tile-*.rels'),key=lambda p:int(p.stem[5:])):
        h.update(s.name.encode()+b'\n')
        for l in s.open('rb'):
            if not l.startswith(b'# Total '): h.update(l)
    return h.hexdigest()[:12]
def load(d):
    log=Path(d,'run-1','stderr.log').read_text(errors='replace')
    k={n:float(s) for n,s,_ in re.findall(r'profile kernel=(.+?) seconds=([\d.]+) launches=(\d+)',log)}
    c={n:int(v) for n,v in re.findall(r'profile count=(\S+) total=(\d+)',log)}
    return k,c,cert(Path(d,'run-1','rels'))
rows=[(d,)+load(d) for d in sys.argv[1:]]
for d,k,c,h in rows: print(d,'cert',h,'marked',c.get('marked'),'hits0',c.get('hits0'),'hits1',c.get('hits1'),'filtered',c.get('filtered'),'cof_both',c.get('cof_both'),'fallback',c.get('resieve_fallback',0))
ks=sorted(set().union(*[r[1] for r in rows]))
for n in ks:
    if any(r[1].get(n,0)>=0.002 for r in rows): print('  %-28s'%n,' '.join('%8.4f'%r[1].get(n,0) for r in rows))
res=lambda k:sum(v for n,v in k.items() if n in('walk','walk_fk','trial_hits','wide_strip_csr','slots_csr','queue_csr','bucket_hits','wide_pack','bits_list'))
print('  resieve-kernels',' '.join('%8.4f'%res(r[1]) for r in rows))
for d,k,c,h in rows:
    ex={n:v for n,v in c.items() if n.startswith('resieve') }
    if ex: print(d,ex)
