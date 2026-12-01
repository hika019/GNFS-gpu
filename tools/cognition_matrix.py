"""Re-solve a saved CADO matrix with Cognition in an isolated output directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import uuid

from tools import finish


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir', type=Path, required=True, help='existing CPU CADO work directory')
    parser.add_argument('--output-dir', type=Path, required=True, help='new directory; existing output is refused')
    parser.add_argument('--threads', type=int, default=os.cpu_count() or 1)
    finish.add_cado_options(parser)
    args = parser.parse_args()
    finish.resolve_cado_options(args, parser)
    if args.cado_backend != 'cognition' or args.threads < 1:
        parser.error('this trial requires --cado-backend cognition and positive threads')
    base = Path(os.environ.get('BUILD_WORKING_DIRECTORY', os.getcwd()))
    args.work_dir = (base / args.work_dir).resolve()
    args.output_dir = (base / args.output_dir).resolve()
    if args.output_dir.exists():
        parser.error('--output-dir must be a new directory')
    required = ('sparse.bin', 'sparse.rw.bin', 'sparse.cw.bin', 'dense.bin',
                'dense.rw.bin', 'dense.cw.bin', 'poly', 'purged.gz', 'index.gz')
    for suffix in required:
        if not (args.work_dir / 'cado' / ('gnfs.' + suffix)).is_file():
            parser.error(f'missing input: cado/gnfs.{suffix}')
    poly = (args.work_dir / 'cado/gnfs.poly').read_text()
    n = int(re.search(r'^n:\s*(\d+)', poly, re.M)[1])
    gpu_info = finish.probe_cado_gpu(args)
    image = subprocess.check_output(['docker', 'image', 'inspect', '--format', '{{.Id}}', args.image], text=True).strip()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    helper = Path(__file__).parent / 'cado-gpu/matrix-run.py'
    if not helper.is_file():
        from python.runfiles import runfiles
        helper = Path(runfiles.Create().Rlocation('_main/tools/cado-gpu/matrix-run.py'))
    shutil.copyfile(helper, args.output_dir / 'run.py')
    cmd = ['docker', 'run', '--rm', '--name', 'gnfs-matrix-' + uuid.uuid4().hex,
           '--hostname', 'buildkitsandbox', *finish.cado_gpu_options(args),
           '-v', f'{args.work_dir}:/input:ro', '-v', f'{args.output_dir}:/work',
           args.image, 'python3', '/work/run.py', '--threads', str(args.threads)]
    started = time.monotonic()
    factors, _ = finish.run_cado(cmd, args.output_dir / 'finish.log', n)
    with (args.work_dir / 'cado/gnfs.sparse.bin').open('rb') as matrix:
        matrix_hash = hashlib.file_digest(matrix, 'sha256').hexdigest()
    finish.atomic_json(args.output_dir / 'factors.json', {
        'n': str(n), 'factors': list(map(str, factors)), 'product_verified': True,
        'cado_image_id': image, 'cado_backend': 'cognition', 'cado_gpus': args.cado_gpus,
        'cado_mpi': args.cado_mpi, 'wall_seconds': time.monotonic() - started,
        'cado_lingen': args.cado_lingen,
        'gpu_info': gpu_info,
        'matrix_sha256': matrix_hash,
        'timings': json.loads((args.output_dir / 'timings.json').read_text()),
    })


if __name__ == '__main__':
    main()
