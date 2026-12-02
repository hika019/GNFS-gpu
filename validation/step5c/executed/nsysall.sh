#!/bin/bash
# nsysall.sh : steady 100-tile nsys windows (S3 tiles 800.., 16K tiles 200..) for master (base) and the 7b032bf final (final3),
# plus dense-test variants with the same final binary (GNFS_RESIEVE_COORD) and the prototypes. Same session, back to back.
cd /c/Users/hikar/develop/GNFS-gpu
G=out/step5c/r4/gpurun.sh
seg() { # name region start bin [env]
  local name=$1 region=$2 start=$3 bin=$4; shift 4
  env "$@" $G nsys-$name out/step5c/seg.sh $region $name $bin $start 100 6 | tail -2
  py -I validation/step5-entry/analyze_nsys.py out/step5c/nsys/$name.sqlite --depth 6 > out/step5c/r4/nsys-$name.json
}
for r in "s3 800" "k16 200"; do set -- $r; reg=$1; st=$2
  seg r4-base-$reg-$st $reg $st base A=1
  seg r4-final3-$reg-$st $reg $st final3 A=1
  seg r4-final3-trial-$reg-$st $reg $st final3 GNFS_RESIEVE_COORD=0
  seg r4-final3-ab-$reg-$st $reg $st final3 GNFS_RESIEVE_COORD=1
  seg r4-proto-walk-$reg-$st $reg $st proto GNFS_RESIEVE_COORD=3
  seg r4-proto-tree-$reg-$st $reg $st proto GNFS_RESIEVE_COORD=4
  seg r4-proto-recip-$reg-$st $reg $st proto GNFS_STRIP_RECIP=1
done
