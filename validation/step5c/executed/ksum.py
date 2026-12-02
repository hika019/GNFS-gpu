import json,sys
for f in sys.argv[1:]:
    d=json.load(open(f)) if f.endswith('.json') else None
    if d is None: continue
    st=d['stage_kernel_ms_all_tiles'];tot=sum(st.values())
    print('==',f,'busy %.3f idle %.3f ms/tile %.3f'%(d['gpu_busy_fraction'],d['gpu_idle_fraction'],d['gpu_busy_ms_per_tile']))
    print(' stages',{k:'%.1f ms %.1f%%'%(v,100*v/tot) for k,v in st.items()},'total %.1f'%tot)
    for k in d['kernels'][:16]: print('  %-16s %6.1f%% %8.2f ms launches %5d med %7.1fus grid %s stage %s'%(k['kernel'],100*k['share'],k['gpu_ms'],k['launches'],k['median_us'],k['median_grid_blocks'],k['stage_ms']))
