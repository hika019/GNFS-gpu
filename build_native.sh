#!/usr/bin/env bash
set -euo pipefail
mode=$1; out=$2; shift 2
mkdir -p "$(dirname "$out")"
if [[ $mode == cpu ]]; then
  exec "${CXX:-g++}" -O3 -std=c++17 -DCPU_ONLY "$@" -o "$out"
fi
[[ $mode == cuda ]] || { echo "mode must be cpu or cuda" >&2; exit 2; }
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
nvcc="$CUDA_HOME/bin/nvcc"
[[ -x $nvcc ]] || { echo "CUDA Toolkit not found: $nvcc" >&2; exit 2; }
major=$("$nvcc" --version | sed -n 's/.*release \([0-9]*\)\..*/\1/p' | head -1)
[[ $major =~ ^[0-9]+$ && $major -ge 13 ]] || { echo 'CUDA Toolkit >= 13 required' >&2; exit 2; }
read -r -a archs <<< "${GNFS_CUDA_ARCHS:-89 120 121}"
flags=()
for arch in "${archs[@]}"; do
  [[ $arch =~ ^[0-9]+$ ]] || exit 2
  flags+=(-gencode "arch=compute_${arch},code=sm_${arch}")
done
if [[ -n ${CXX:-} ]]; then flags+=(-ccbin "$CXX"); fi
exec "$nvcc" -O3 -std=c++17 -I"$CUDA_HOME/include/cccl" "${flags[@]}" "$@" -o "$out"
