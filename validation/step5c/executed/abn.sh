#!/bin/bash
# abn.sh REGION TAG ROUNDS A B : alternating A/B (order AB, BA, AB, ...), warm CUBIN cache, timing off, inflight 6
cd /c/Users/hikar/develop/GNFS-gpu
region=$1; tag=$2; rounds=$3; A=$4; B=$5; mkdir -p out/step5c/r4/ab
for ((round=1; round<=rounds; round++)); do
  if [ $((round%2)) = 0 ]; then order="$B $A"; else order="$A $B"; fi
  for b in $order; do
    out/step5c/r4/gpurun.sh ab-$tag-r$round-$b out/step5c/run1.sh out/step5c/r4/ab/$tag/r$round-$b out/step5c/$b $region 0 | tail -1 || exit 1
  done
done
