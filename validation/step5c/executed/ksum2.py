"""Dense/strip kernel ms of 100-tile nsys windows (analyze_nsys.py JSON) -> table + JSON.
Usage: py -I ksum2.py OUT.json NSYS_JSON..."""
import json, sys
DENSE = ('trial_hits', 'dense_rows', 'dense_prep', 'dense_tree', 'dense_hits', 'walk', 'walk_fk', 'bucket_hits', 'wide_strip_csr', 'wide_strip_tab', 'fill_inv', 'slots_inplace', 'queue_csr', 'csr_fits')
out = {}
for f in sys.argv[2:]:
    d = json.load(open(f)); name = f.replace(chr(92), '/').split('nsys-r4-')[-1][:-5]
    k = {x['kernel']: x for x in d['kernels']}
    st = d['stage_kernel_ms_all_tiles']
    row = {n: {'gpu_ms': k[n]['gpu_ms'], 'launches': k[n]['launches'], 'median_us': k[n]['median_us']} for n in DENSE if n in k}
    row['stage_ms'] = st; row['gpu_busy_ms_per_tile'] = d['gpu_busy_ms_per_tile']; row['gpu_idle_fraction'] = d['gpu_idle_fraction']
    row['window_ms'] = d['window_ms']; row['tiles'] = d['window_tiles_submitted']
    out[name] = row
    print(name.ljust(26), ' '.join(f"{n}={v['gpu_ms']:.2f}" for n, v in row.items() if n in DENSE), '| resieve stage %.1f ms | busy %.3f ms/tile idle %.3f' % (st.get('resieve', 0), d['gpu_busy_ms_per_tile'], d['gpu_idle_fraction']))
json.dump(out, open(sys.argv[1], 'w'), indent=1)
