# CADO-NFS reference build used for yield comparison (tools/cado_compare.py). Build dir is named after the build hostname: run containers with --hostname buildkitsandbox.
FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake libgmp-dev python3 git ca-certificates libhwloc-dev python3-flask python3-requests libmpfr-dev && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 https://gitlab.inria.fr/cado-nfs/cado-nfs.git /cado
WORKDIR /cado
RUN make -j20 cmake && make -j20
