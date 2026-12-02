#!/bin/bash
# Interleaved inflight 6/12 untraced warm timing-off runs (1 measured run per bench invocation) with 100 ms nvidia-smi sampling.
cd /c/Users/hikar/develop/GNFS-gpu
unset GNFS_KERNEL_TIMING GNFS_PROFILE GNFS_NVRTC
BIN=$(cygpath -w $PWD/out/step5-entry/gnfs_native.exe); POLY=$(cygpath -w $PWD/polys/rsa129.poly)
N=114381625757888867669235779976146612010218296721242362562561842935706935245733897830597123563958705058989075147599290026879543541
nvidia-smi --query-gpu=timestamp,power.draw,utilization.gpu,clocks.sm,clocks.mem,temperature.gpu,clocks_event_reasons.active --format=csv -lms 100 > out/step5-entry/inflight-gpu.csv &
SMI=$!
for round in 1 2 3; do
  if [ $round = 2 ]; then order="12 6"; else order="6 12"; fi
  for d in $order; do
    py -m tools.bench --out out/step5-entry/inflight/r$round-i$d --runs 1 --label "warm;timing-off;inflight-$d" --cache-state warm --warm-cache-dir out/step5-entry/warm-cache --kernel-timing off -- "$BIN" $N --poly-file "$POLY" --B 6000000 --lp 268435456 --k 2 --width 8192 --height 4096 --q-min 1000000 --q-max 1003000 --q-tiles 8 --tiles 1760 --log-every 100 --gpu-inflight $d --relation-dir '{rels}' > /dev/null || { kill $SMI; exit 1; }
  done
done
kill $SMI
