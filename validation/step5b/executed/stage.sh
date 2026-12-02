#!/bin/bash
# stage.sh DIR : copy the current bazel gnfs_native build into out/step5b/DIR
cd /c/Users/hikar/develop/GNFS-gpu && mkdir -p out/step5b/$1 && rm -f out/step5b/$1/gnfs_native.exe out/step5b/$1/gnfs_native.exe.runfiles_manifest && cp bazel-bin/gnfs_native.exe bazel-bin/gnfs_native.exe.runfiles_manifest out/step5b/$1/ && chmod u+w out/step5b/$1/* && sha256sum out/step5b/$1/gnfs_native.exe
