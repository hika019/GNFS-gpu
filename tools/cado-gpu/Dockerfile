FROM nvidia/cuda:13.0.2-devel-ubuntu24.04

ARG COGNITION_REV=b5ca9c4fd3e331edc8978f93830f8de1e8dda70c
ARG CUDA_ARCH=89
ARG JOBS=8
ARG NCCL_VERSION=2.28.3-1+cuda13.0
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake git ca-certificates libgmp-dev libhwloc-dev zlib1g-dev \
    libmpfr-dev python3 python3-flask python3-requests libopenmpi-dev openmpi-bin \
    libnccl-dev="${NCCL_VERSION}" libnccl2="${NCCL_VERSION}" && rm -rf /var/lib/apt/lists/*
RUN git init /cado && git -C /cado remote add origin https://github.com/cognition-research/cado-nfs-public.git \
    && git -C /cado fetch --depth 1 origin "${COGNITION_REV}" \
    && git -C /cado checkout --detach FETCH_HEAD
WORKDIR /cado
RUN ENABLE_SHARED=1 force_build_tree=/cado/build/buildkitsandbox make -j"${JOBS}" \
    && NO_PYTHON_CHECK=1 ENABLE_SHARED=1 MPI=1 force_build_tree=/cado/build/cognition-la \
       make -j"${JOBS}" bwc_full_gf2
# No NVLink-SHARP plugin: NCCL also supports PCIe/network configurations. Embed
# forward-compatible PTX as well as the selected architecture's native cubin.
COPY single-gpu-combine.patch /tmp/single-gpu-combine.patch
RUN git apply /tmp/single-gpu-combine.patch \
    && make -C gpu-siever -j"${JOBS}" matmul-cuda libbwccomm_nccl.so libbwclingenft_cuda.so \
      CADO_BUILD=/cado/build/cognition-la CUDA_ARCH="${CUDA_ARCH}" \
      NVCCFLAGS="-O3 -std=c++17 --extended-lambda -gencode arch=compute_${CUDA_ARCH},code=sm_${CUDA_ARCH} -gencode arch=compute_${CUDA_ARCH},code=compute_${CUDA_ARCH}" \
    && make -C gpu-siever install-matmul install-lingenft CADO_BUILD=/cado/build/cognition-la \
    && cp gpu-siever/libbwccomm_nccl.so /cado/build/cognition-la/linalg/bwc/
COPY bwc-gpu /usr/local/bin/cognition-bwc
COPY glingen /tmp/glingen-wrapper
COPY gpu-info.cu /tmp/gpu-info.cu
RUN chmod +x /usr/local/bin/cognition-bwc \
    && mv /cado/build/cognition-la/linalg/bwc/glingen /cado/build/cognition-la/linalg/bwc/glingen.real \
    && cp /tmp/glingen-wrapper /cado/build/cognition-la/linalg/bwc/glingen \
    && chmod +x /cado/build/cognition-la/linalg/bwc/glingen \
    && nvcc -O2 -DCOGNITION_MIN_SM=${CUDA_ARCH} /tmp/gpu-info.cu -o /usr/local/bin/cognition-info \
    && printf '%s\n' "${COGNITION_REV}" > /cado/COGNITION_REV
ENV BWC_LA_BUILD=/cado/build/cognition-la \
    OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

# Large-input sieving uses the same fork's 64-bit prime certificates and
# up-to-120-bit cofactor pipeline, including CADO facul for pending sides.
COPY ada-sieve.patch /tmp/ada-sieve.patch
RUN git apply /tmp/ada-sieve.patch \
    && make -C gpu-siever -j"${JOBS}" glas-gpu \
      CADO_BUILD=/cado/build/buildkitsandbox CUDA_ARCH="${CUDA_ARCH}" \
      NVCCFLAGS="-O3 -std=c++17 --extended-lambda -gencode arch=compute_${CUDA_ARCH},code=sm_${CUDA_ARCH} -gencode arch=compute_${CUDA_ARCH},code=compute_${CUDA_ARCH}" \
    && cp gpu-siever/glas-gpu /usr/local/bin/cognition-glas

