#!/bin/bash
# usage: gpurun.sh LABEL cmd...   ; appends label,start,end,elapsed,rc to gpu-time.log
LOG=/c/Users/hikar/develop/GNFS-gpu/out/step5c/gpu-time.log
label=$1; shift
s=$(date -u +%s.%N); su=$(date -u +%FT%T.%3NZ)
"$@"; rc=$?
e=$(date -u +%s.%N); eu=$(date -u +%FT%T.%3NZ)
el=$(awk -v a=$s -v b=$e "BEGIN{printf \"%.3f\", b-a}")
echo "$label,$su,$eu,$el,$rc" >> $LOG
tot=$(awk -F, '{t+=$4} END{print t}' $LOG)
echo "== $label rc=$rc elapsed=${el}s cumulative=${tot}s"
exit $rc
