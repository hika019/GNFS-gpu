#!/bin/bash
# abenvn.sh REGION TAG ROUNDS BIN : same binary, alternating GNFS_RESIEVE_COORD=0 (trial division, label trial) and 2 (lattice-row congruence, label row)
cd /c/Users/hikar/develop/GNFS-gpu
region=$1; tag=$2; rounds=$3; bin=$4
for ((round=1; round<=rounds; round++)); do
  if [ $((round%2)) = 0 ]; then order="row trial"; else order="trial row"; fi
  for v in $order; do
    if [ $v = trial ]; then e=GNFS_RESIEVE_COORD=0; else e=GNFS_RESIEVE_COORD=2; fi
    out/step5c/r4/gpurun.sh abenv-$tag-r$round-$v out/step5c/run1.sh out/step5c/r4/abenv/$tag/r$round-$v out/step5c/$bin $region 0 $e | tail -1 || exit 1
  done
done
