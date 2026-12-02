#!/bin/bash
# ncu.sh NAME BINDIR REGEX [env...] : ncu of selected kernels on 3 S3 tiles (timing-free run, clocks not locked)
cd /c/Users/hikar/develop/GNFS-gpu
name=$1; bin=$2; regex=$3; shift 3
for kv in "$@"; do export "$kv"; done
export CUDA_CACHE_DISABLE=1 GNFS_NVRTC_CACHE=$(cygpath -w $PWD/out/step5c/warm-cache) GNFS_KERNEL_TIMING=0
NCU="/c/Program Files/NVIDIA Corporation/Nsight Compute 2026.3.1/ncu.bat"
N=114381625757888867669235779976146612010218296721242362562561842935706935245733897830597123563958705058989075147599290026879543541
mkdir -p out/step5c/ncu; rm -rf out/step5c/ncu/rels-$name; mkdir -p out/step5c/ncu/rels-$name
"$NCU" --clock-control none --kernel-name "regex:$regex" --launch-count 12 --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct,smsp__warp_issue_stalled_membar_per_warp_active.pct,smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct,smsp__warp_issue_stalled_wait_per_warp_active.pct,launch__grid_size --csv "$(cygpath -w $PWD/$bin/gnfs_native.exe)" $N --poly-file "$(cygpath -w $PWD/polys/rsa129.poly)" --B 6000000 --lp 268435456 --k 2 --width 8192 --height 4096 --q-min 1000000 --q-max 1003000 --q-tiles 8 --tiles 3 --gpu-inflight 1 --relation-dir "$(cygpath -w $PWD/out/step5c/ncu/rels-$name)" > out/step5c/ncu/$name.csv 2> out/step5c/ncu/$name.err
echo "ncu $name rc=$?"
