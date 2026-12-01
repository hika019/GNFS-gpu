"""Fetch a pinned SVN revision over WebDAV, one checked-in sha256 per file.

The manifest (written by tools/svn_manifest.py) is the source of truth: every
listed file is downloaded from <base_url>/!svn/bc/<revision>/<path>/<file> and
checked against its sha256; nothing is crawled at fetch time. Starlark only:
no svn client, Python or curl is needed. Downloads run concurrently.
"""

_SAFE = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-._~/"
_HEX = "0123456789ABCDEF"
_PRINTABLE = " !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~"

def _quote(path):
    """Percent-encode a relative path ('/' kept). Printable ASCII only."""
    out = []
    for c in path.elems():
        if c in _SAFE:
            out.append(c)
        else:
            i = _PRINTABLE.find(c)
            if i < 0:
                fail("non-printable or non-ASCII manifest path: " + path)
            b = 0x20 + i
            out.append("%" + _HEX[b // 16] + _HEX[b % 16])
    return "".join(out)

def _entries(ctx):
    text = ctx.read(ctx.attr.manifest)
    header = {}
    files = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            key, sep, value = line[1:].partition(":")
            if sep:
                header[key.strip()] = value.strip()
            continue
        sha, sep, path = line.partition("  ")
        if not sep or len(sha) != 64 or not path or path.startswith("/") or ".." in path.split("/"):
            fail("bad manifest line: " + line)
        files.append((path, sha))
    for key, want in [("base_url", ctx.attr.base_url.rstrip("/")), ("path", ctx.attr.path.strip("/")), ("revision", str(ctx.attr.revision))]:
        if header.get(key) != want:
            fail("manifest %s is %r, expected %r" % (key, header.get(key), want))
    return files

def _strip(args):
    strip = 0
    for a in args:
        if a.startswith("-p") and a[2:].isdigit():
            strip = int(a[2:])
        else:
            fail("unsupported patch arg " + a + " (only -pN)")
    return strip

def _impl(ctx):
    root = "%s/!svn/bc/%d/%s/" % (ctx.attr.base_url.rstrip("/"), ctx.attr.revision, ctx.attr.path.strip("/"))
    pending = []
    for path, sha in _entries(ctx):
        if any([path.startswith(p) for p in ctx.attr.exclude]):
            continue
        pending.append(ctx.download(url = root + _quote(path), output = path, sha256 = sha, block = False))
    for p in pending:
        p.wait()
    strip = _strip(ctx.attr.patch_args)
    for patch in ctx.attr.patches:
        ctx.patch(patch, strip = strip)
    ctx.file("BUILD.bazel", ctx.read(ctx.attr.build_file))
    ctx.file("REPO.bazel", "")

svn_webdav_repository = repository_rule(
    implementation = _impl,
    attrs = {
        "base_url": attr.string(mandatory = True),
        "revision": attr.int(mandatory = True),
        "path": attr.string(mandatory = True),
        "manifest": attr.label(mandatory = True, allow_single_file = True),
        "build_file": attr.label(mandatory = True, allow_single_file = True),
        "patches": attr.label_list(allow_files = True),
        "patch_args": attr.string_list(default = ["-p1"]),
        "exclude": attr.string_list(doc = "manifest path prefixes not to fetch"),
    },
)
