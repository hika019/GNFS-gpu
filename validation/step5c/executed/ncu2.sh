#!/bin/bash
# ncu2.sh NAME BINDIR KERNEL [env...] : ncu of one kernel on S3 tiles 0-2 (inflight 1, no timing, clocks not locked).
# ncu serializes kernels: use for DRAM bytes / stalls / occupancy only, never for wall time.
cd /c/Users/hikar/develop/GNFS-gpu
name=$1; bin=$2; kern=$3; shift 3
for kv in "$@"; do export "$kv"; done
export CUDA_CACHE_DISABLE=1 GNFS_NVRTC_CACHE=$(cygpath -w $PWD/out/step5c/warm-cache) GNFS_KERNEL_TIMING=0
NCU="/c/Program Files/NVIDIA Corporation/Nsight Compute 2026.3.1/ncu.bat"
N=114381625757888867669235779976146612010218296721242362562561842935706935245733897830597123563958705058989075147599290026879543541
mkdir -p out/step5c/r4/ncu; rm -rf out/step5c/r4/ncu/rels-$name; mkdir -p out/step5c/r4/ncu/rels-$name
M=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,sm__warps_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread,launch__grid_size,launch__block_size,smsp__inst_executed.sum,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct,smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct,smsp__warp_issue_stalled_wait_per_warp_active.pct,smsp__warp_issue_stalled_branch_resolving_per_warp_active.pct,smsp__warp_issue_stalled_no_instruction_per_warp_active.pct,smsp__warp_issue_stalled_selected_per_warp_active.pct,smsp__warp_issue_stalled_not_selected_per_warp_active.pct
"$NCU" --clock-control none --kernel-name "regex:^$kern\$" --launch-count 6 --metrics $M --csv "$(cygpath -w $PWD/$bin/gnfs_native.exe)" $N --poly-file "$(cygpath -w $PWD/polys/rsa129.poly)" --B 6000000 --lp 268435456 --k 2 --width 8192 --height 4096 --q-min 1000000 --q-max 1003000 --q-tiles 8 --tiles 3 --gpu-inflight 1 --relation-dir "$(cygpath -w $PWD/out/step5c/r4/ncu/rels-$name)" > out/step5c/r4/ncu/$name.csv 2> out/step5c/r4/ncu/$name.err
echo "ncu $name rc=$?"
