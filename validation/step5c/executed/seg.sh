#!/bin/bash
# seg.sh REGION NAME BINDIR START COUNT INFLIGHT -- nsys trace of tiles [START, START+COUNT) using shard resume
# REGION s3|k16; reference shards from ab/REGION/ref-base/run-1/rels
cd /c/Users/hikar/develop/GNFS-gpu/out/step5c
region=$1; name=$2; bin=$3; start=$4; count=$5; inflight=$6
case $region in s3) args="--width 8192 --height 4096 --q-tiles 8";; k16) args="--width 16384 --height 8192 --q-tiles 2";; esac
ref=ref/$region/run-1/rels
rels=nsys/rels-$name; rm -rf $rels; mkdir -p $rels; cp $ref/manifest.txt $rels/
for ((i=0;i<start;i++)); do cp $ref/tile-$i.rels $rels/; done
export GNFS_NVRTC_CACHE="$(cygpath -w $PWD/warm-cache)" CUDA_CACHE_DISABLE=1 GNFS_KERNEL_TIMING=0
NSYS="/c/Program Files/NVIDIA Corporation/Nsight Systems 2026.3.2/target-windows-x64/nsys.exe"
BIN=$(cygpath -w $PWD/$bin/gnfs_native.exe); POLY=$(cygpath -w /c/Users/hikar/develop/GNFS-gpu/polys/rsa129.poly)
N=114381625757888867669235779976146612010218296721242362562561842935706935245733897830597123563958705058989075147599290026879543541
"$NSYS" profile -t cuda -s none --cpuctxsw=none --cuda-event-trace=false -o nsys/$name --force-overwrite=true "$BIN" $N --poly-file "$POLY" --B 6000000 --lp 268435456 --k 2 $args --q-min 1000000 --q-max 1003000 --tiles $((start+count)) --log-every 100 --gpu-inflight $inflight --relation-dir "$(cygpath -w $PWD/$rels)" > nsys/$name.stdout 2>&1 || exit 1
"$NSYS" export --type sqlite -o nsys/$name.sqlite --force-overwrite=true nsys/$name.nsys-rep >/dev/null 2>&1
bad=0; for ((i=start;i<start+count;i++)); do cmp -s <(grep -v '^# Total' $ref/tile-$i.rels) <(grep -v '^# Total' $rels/tile-$i.rels) || bad=$((bad+1)); done
echo "segment $name tiles $start..$((start+count-1)) shard_mismatches=$bad"
