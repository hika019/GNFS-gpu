"""Write a pinned file manifest for tools/svn.bzl from an SVN WebDAV server.

Crawls the HTML directory listings of <base_url>/!svn/bc/<revision>/<path>/,
downloads every file once and writes "sha256  relative/path" lines (sorted).
Standard library only; no svn client.

Example:
  python tools/svn_manifest.py https://svn.code.sf.net/p/msieve/code trunk 1136 \
      third_party/msieve/r1136.manifest --exclude bin/ build. cub/
"""
import argparse
import concurrent.futures
import hashlib
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

AGENT = 'svn-manifest/1.0'
LINK = re.compile(r'<li><a href="([^"]+)">')


def fetch(url, attempts=4):
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers={'User-Agent': AGENT})
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except OSError:
            if attempt + 1 == attempts:
                raise
            time.sleep(2 ** attempt)


def listing(html):
    """Entries of one directory listing: (escaped href, is_dir)."""
    out = []
    for href in LINK.findall(html):
        if href in ('../', '..') or href.startswith(('/', '?', '#')) or '://' in href:
            continue
        out.append((href, href.endswith('/')))
    return out


def excluded(path, prefixes):
    return any(path.startswith(p) for p in prefixes)


def crawl(root, prefixes):
    """Relative (unescaped) paths of all files below root, skipping excluded prefixes."""
    files, todo = [], ['']
    while todo:
        directory = todo.pop()
        for href, is_dir in listing(fetch(root + urllib.parse.quote(directory)).decode('utf-8')):
            path = directory + urllib.parse.unquote(href)
            if excluded(path, prefixes):
                continue
            (todo if is_dir else files).append(path)
    return sorted(files)


def manifest_text(base_url, path, revision, prefixes, digests):
    head = [f'# svn_webdav manifest: {base_url}/!svn/bc/{revision}/{path}/',
            f'# base_url: {base_url}', f'# path: {path}', f'# revision: {revision}',
            '# excluded prefixes: ' + (' '.join(prefixes) or '(none)')]
    return '\n'.join(head + [f'{digests[p]}  {p}' for p in sorted(digests)]) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('base_url')
    parser.add_argument('path')
    parser.add_argument('revision', type=int)
    parser.add_argument('output', type=Path)
    parser.add_argument('--exclude', nargs='*', default=[], help='relative path prefixes to skip')
    args = parser.parse_args(argv)
    base = args.base_url.rstrip('/')
    root = f'{base}/!svn/bc/{args.revision}/{args.path.strip("/")}/'
    files = crawl(root, args.exclude)
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        bodies = pool.map(lambda p: fetch(root + urllib.parse.quote(p)), files)
        digests = {p: hashlib.sha256(b).hexdigest() for p, b in zip(files, bodies)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(manifest_text(base, args.path.strip('/'), args.revision, args.exclude, digests),
                           encoding='utf-8', newline='\n')
    print(f'{len(digests)} files -> {args.output}')


if __name__ == '__main__':
    main()
