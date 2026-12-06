# SHA256 values from NVIDIA redistrib_13.0.2.json; native execution only.
def _impl(ctx):
    os = ctx.os.name.lower()
    arch = ctx.os.arch.lower()
    if "windows" in os and arch in ["amd64", "x86_64"]:
        platform = "windows-x86_64"
        ext = ".zip"
        sha = "8c50a52467826167e0dbe99936140c52d62272bfc5849fe2d6587d050c8c5d29"
    elif "linux" in os and arch in ["amd64", "x86_64"]:
        platform = "linux-x86_64"
        ext = ".tar.xz"
        sha = "00038aac08e1dba6f1933237dbfb217ac6452ae24fab970edcac808f103ca64b"
    elif "linux" in os and arch in ["aarch64", "arm64"]:
        platform = "linux-sbsa"
        ext = ".tar.xz"
        sha = "decf9977ab114ff195c8cdfce6fbc94aea4a62efdae628092cbb9fd1c31cda1a"
    else:
        fail("Unsupported NVRTC host: %s %s" % (os, arch))
    stem = "cuda_nvrtc-" + platform + "-13.0.88-archive"
    ctx.download_and_extract(url = "https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvrtc/" + platform + "/" + stem + ext, sha256 = sha, stripPrefix = stem)
    # CUDA 13 Windows redistributions may place DLLs under bin/x64.
    # Inspect the extracted archive before generating BUILD: Bazel 8 rejects
    # unmatched globs, and an empty runtime must not pass silently.
    if platform == "windows-x86_64":
        filename = "nvrtc64_130_0.dll"
        dirs = ["bin/x64", "bin", "lib/x64", "lib"]
        pattern = "*.dll"
    else:
        filename = "libnvrtc.so.13"
        dirs = ["lib", "lib64"]
        pattern = "*.so*"
    for directory in dirs:
        if ctx.path(directory + "/" + filename).exists:
            if platform == "windows-x86_64":
                builtins = directory + "/nvrtc-builtins64_130.dll"
                if not ctx.path(builtins).exists:
                    fail("NVRTC builtins missing from pinned archive: " + builtins)
            else:
                builtins = directory + "/libnvrtc-builtins.so.13.0"
                if not ctx.path(builtins).exists:
                    fail("NVRTC builtins missing from pinned archive: " + builtins)
            ctx.file("BUILD.bazel", """filegroup(
    name = "runtime",
    srcs = glob([%s], allow_empty = False),
    visibility = ["//visibility:public"],
)
""" % repr(directory + "/" + pattern))
            return
    fail("NVRTC %s not found in %s after extracting %s" % (filename, dirs, stem))
nvrtc_repository = repository_rule(implementation = _impl)
