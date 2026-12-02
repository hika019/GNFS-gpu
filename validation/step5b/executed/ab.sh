#!/bin/bash
# ab.sh REGION OUTTAG : alternating base/new3 runs (3 rounds; order AB, BA, AB), warm, timing off, inflight 6
cd /c/Users/hikar/develop/GNFS-gpu
region=$1; tag=$2
nvidia-smi --query-gpu=timestamp,power.draw,utilization.gpu,clocks.sm,memory.used --format=csv -lms 200 > out/step5b/ab/$tag-smi.csv &
SMI=$!
for round in 1 2 3; do
  if [ $round = 2 ]; then order="new3 base"; else order="base new3"; fi
  for b in $order; do
    out/step5b/gpurun.sh ab-$tag-r$round-$b out/step5b/run1.sh out/step5b/ab/$tag/r$round-$b out/step5b/$b $region 0 || { kill $SMI; exit 1; }
  done
done
kill $SMI
