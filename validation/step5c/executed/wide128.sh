#!/bin/bash
# wide128.sh BINDIR OUTDIR : 128-bit fixture (validation/step4/wide128.poly); expected relation 2,1:8000000b,80000407,800007d1,4000e58bb:25
cd /c/Users/hikar/develop/GNFS-gpu
export GNFS_NVRTC_CACHE=$(cygpath -w $PWD/out/step5c/warm-cache) CUDA_CACHE_DISABLE=1
py -m tools.bench --out $2 --runs 1 --label wide128 -- "$(cygpath -w $PWD/$1/gnfs_native.exe)" 10763 --poly-file validation/step4/wide128.poly --B 100 --width 8 --height 1 --tiles 1 --all --rho 1048576 --curves 8 --ecm-b1 2000 --lpb0 39 --lpb1 39 --k 4 --relation-dir '{rels}' > /dev/null
grep -v '^#' $2/run-1/rels/tile-0.rels
