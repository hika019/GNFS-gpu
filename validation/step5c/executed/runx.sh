#!/bin/bash
# usage: runx.sh OUTDIR BINDIR "gnfs args after N/poly/B/lp/k/q-range" [env...]
cd /c/Users/hikar/develop/GNFS-gpu
out=$1; bin=$2; args=$3; shift 3
N=114381625757888867669235779976146612010218296721242362562561842935706935245733897830597123563958705058989075147599290026879543541
POLY=$(cygpath -w $PWD/polys/rsa129.poly)
unset GNFS_PROFILE GNFS_NVRTC
export CUDA_CACHE_DISABLE=1 GNFS_NVRTC_CACHE=$(cygpath -w $PWD/out/step5c/warm-cache) GNFS_KERNEL_TIMING=0
for kv in "$@"; do export "$kv"; done
py -m tools.bench --out $out --runs 1 -- "$(cygpath -w $PWD/$bin/gnfs_native.exe)" $N --poly-file "$POLY" --B 6000000 --lp 268435456 --k 2 --q-min 1000000 --q-max 1003000 $args --log-every 1 --relation-dir '{rels}' > /dev/null
