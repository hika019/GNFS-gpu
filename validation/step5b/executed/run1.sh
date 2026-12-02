#!/bin/bash
# usage: run1.sh OUTDIR BINDIR REGION [timing(0|1)] [extra env...]
# REGION: s3 | k16 | s3short ; warm CUBIN cache shared in out/step5b/warm-cache
cd /c/Users/hikar/develop/GNFS-gpu
out=$1; bin=$2; region=$3; timing=${4:-0}; shift 4
N=114381625757888867669235779976146612010218296721242362562561842935706935245733897830597123563958705058989075147599290026879543541
POLY=$(cygpath -w $PWD/polys/rsa129.poly)
case $region in
 s3) args="--width 8192 --height 4096 --q-tiles 8 --tiles 1760";;
 s3short) args="--width 8192 --height 4096 --q-tiles 8 --tiles 220";;
 k16) args="--width 16384 --height 8192 --q-tiles 2 --tiles 440";;
 k16short) args="--width 16384 --height 8192 --q-tiles 2 --tiles 56";;
esac
unset GNFS_PROFILE GNFS_NVRTC
export CUDA_CACHE_DISABLE=1 GNFS_NVRTC_CACHE=$(cygpath -w $PWD/out/step5b/warm-cache) GNFS_KERNEL_TIMING=$timing GNFS_KERNEL_SAMPLE_EVERY=16
for kv in "$@"; do export "$kv"; done
py -m tools.bench --out $out --runs 1 --label "$region;timing=$timing" -- "$(cygpath -w $PWD/$bin/gnfs_native.exe)" $N --poly-file "$POLY" --B 6000000 --lp 268435456 --k 2 --q-min 1000000 --q-max 1003000 $args --log-every 100 --relation-dir '{rels}' > /dev/null
