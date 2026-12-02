#!/bin/bash
# ab.sh REGION OUTTAG A B : alternating A/B runs (3 rounds; order AB, BA, AB), warm, timing off, inflight 6
cd /c/Users/hikar/develop/GNFS-gpu
region=$1; tag=$2; A=$3; B=$4; mkdir -p out/step5c/ab
for round in 1 2 3; do
  if [ $round = 2 ]; then order="$B $A"; else order="$A $B"; fi
  for b in $order; do
    out/step5c/gpurun.sh ab-$tag-r$round-$b out/step5c/run1.sh out/step5c/ab/$tag/r$round-$b out/step5c/$b $region 0 || exit 1
  done
done
