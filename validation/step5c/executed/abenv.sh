#!/bin/bash
# abenv.sh REGION TAG BIN : alternating BIN with GNFS_RESIEVE_COORD=0 (label trial) vs default (label row), 3 rounds
cd /c/Users/hikar/develop/GNFS-gpu
region=$1; tag=$2; bin=$3
for round in 1 2 3; do
  if [ $round = 2 ]; then order="row trial"; else order="trial row"; fi
  for v in $order; do
    if [ $v = trial ]; then e=GNFS_RESIEVE_COORD=0; else e=GNFS_RESIEVE_COORD=2; fi
    out/step5c/gpurun.sh ab-$tag-r$round-$v out/step5c/run1.sh out/step5c/ab/$tag/r$round-$v out/step5c/$bin $region 0 $e || exit 1
  done
done
