#!/bin/bash
# usage: s3win.sh NAME DELAY DURATION [extra native args...]
cd /c/Users/hikar/develop/GNFS-gpu/out/step5-entry
name=$1; delay=$2; dur=$3; shift 3
export GNFS_NVRTC_CACHE="$(cygpath -w $PWD/warm-cache)" CUDA_CACHE_DISABLE=1 GNFS_KERNEL_TIMING=0
NSYS="/c/Program Files/NVIDIA Corporation/Nsight Systems 2026.3.2/target-windows-x64/nsys.exe"
BIN=$(cygpath -w $PWD/gnfs_native.exe); POLY=$(cygpath -w /c/Users/hikar/develop/GNFS-gpu/polys/rsa129.poly)
N=114381625757888867669235779976146612010218296721242362562561842935706935245733897830597123563958705058989075147599290026879543541
"$NSYS" profile -t cuda -s none --cpuctxsw=none --cuda-event-trace=false -y $delay -d $dur --kill=false -o nsys/$name --force-overwrite=true "$BIN" $N --poly-file "$POLY" --B 6000000 --lp 268435456 --k 2 --width 8192 --height 4096 --q-min 1000000 --q-max 1003000 --q-tiles 8 --tiles 1760 --log-every 100 --relation-dir "$(cygpath -w $PWD/nsys/rels-$name)" "$@" > nsys/$name.stdout 2>&1
# wait for the detached native process to finish
sleep 1; while tasklist //FI "IMAGENAME eq gnfs_native.exe" | grep -q gnfs_native; do sleep 0.5; done
