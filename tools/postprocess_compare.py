"""Compare postprocessors on identical exact relations and an identical GF(2) matrix.

This is an opt-in experiment, never a production backend selector. An insufficient
relation set is recorded as an incomplete comparison, not a successful benchmark.
"""
import argparse
import gzip
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import threading
import time

from tools import finish, la_backend, msieve


digest = la_backend.file_sha256
words = la_backend._read_u32_words
columns = la_backend.iter_msieve_columns
export_matrix = la_backend.export_msieve_to_cado
verify_dependencies = la_backend.verify_gf2_dependencies


def _dir_size(path):
    root = Path(path)
    if not root.exists():
        return 0
    total = 0
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            try:
                total += (Path(dirpath) / fn).stat().st_size
            except OSError:
                pass
    return total


def _file_size(path):
    p = Path(path)
    try:
        return int(p.stat().st_size) if p.is_file() else 0
    except OSError:
        return 0


def _summarize_numeric(values):
    nums = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if not nums:
        return None
    return {
        'median': statistics.median(nums),
        'min': min(nums),
        'max': max(nums),
        'n': len(nums),
    }


def _summarize_la_runs(runs):
    return {
        'runs': runs,
        'wall_seconds': _summarize_numeric([r.get('wall_seconds') for r in runs]),
        'peak_rss_bytes': _summarize_numeric([r.get('peak_rss_bytes') for r in runs]),
    }


def stop_container(command):
    if command and command[0] == 'docker' and '--name' in command:
        la_backend.stop_docker_container(command[command.index('--name') + 1])


def run_logged(command, log, timeout=600, cwd=None):
    rc, wall, peak = la_backend.run_process_logged(
        command,
        log,
        cwd=cwd,
        timeout=timeout,
        on_abort=lambda: stop_container(command),
    )
    if rc:
        raise RuntimeError(f'command exited {rc}: see {log}')
    return wall, peak


def directory_job(directory):
    return json.loads((Path(directory) / 'comparison-job.json').read_text(encoding='utf-8'))


def _link_or_copy(source, target):
    src = Path(source)
    dst = Path(target)
    dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def _run_msieve_sqrt_trial(original, trial, dependency, executable, threads, n, timeout):
    """Run Msieve `-nc3` on an isolated copy of cycles + supplied dependency vector."""
    trial.mkdir(parents=True, exist_ok=True)
    for name in ('job.dat', 'job.fb', 'job.dat.cyc'):
        shutil.copyfile(original / name, trial / name)
    shutil.copyfile(dependency, trial / 'job.dat.dep')
    command = [
        str(executable), '-nc3', '-z', '-s', 'job.dat', '-nf', 'job.fb',
        '-l', 'backend.log', '-t', str(threads), '-v', str(n),
    ]
    sqrt_log = trial / 'sqrt.log'
    wall, peak = run_logged(command, sqrt_log, timeout=timeout, cwd=trial)
    text = sqrt_log.read_text(encoding='utf-8', errors='replace')
    factors, _ = msieve.parse_output(text)
    factors = msieve.complete_factors(factors, n)
    verified = msieve.verified_factors(factors, n)
    return {
        'sqrt_seconds': wall,
        'sqrt_peak_rss_bytes': peak,
        'product_verified': verified,
        'factors': list(map(str, factors)),
    }


def compare_matrix(directory, executable, image, threads, timeout=600,
                   *, la_runs=1, cognition_image=None):
    """Solve Msieve's saved reduced matrix across backends; reuse its exact cycle map."""
    if la_runs < 1:
        raise ValueError('la_runs must be >= 1')
    directory = Path(directory)
    original = directory / 'msieve'
    trial = directory / 'same-matrix'
    if trial.exists():
        shutil.rmtree(trial)
    trial.mkdir(parents=True)

    matrix = original / 'job.dat.mat'
    export_started = time.perf_counter()
    result = export_matrix(matrix, trial / 'matrix.bin')
    result['export_seconds'] = time.perf_counter() - export_started
    result['msieve_dependencies'] = verify_dependencies(matrix, original / 'job.dat.dep')

    job = directory_job(directory)
    n = job['n']

    # Optional Msieve log fill-in / weight extraction from original run.
    msieve_summary_path = directory / 'filtering.json'
    if msieve_summary_path.is_file():
        msieve_summary = json.loads(msieve_summary_path.read_text(encoding='utf-8'))
        for key in ('initial_matrix_nnz', 'reduced_matrix_nnz', 'fill_in_ratio'):
            if key in msieve_summary:
                result[key] = msieve_summary[key]

    # Repeated same-matrix Msieve Block Lanczos runs (skip_matbuild=1 on identical job.dat.mat).
    msieve_la_runs = []
    for run_idx in range(1, la_runs + 1):
        run_dir = trial / f'msieve-la-run-{run_idx}'
        run_dir.mkdir(parents=True)
        for name in ('job.dat', 'job.fb', 'job.dat.cyc'):
            shutil.copyfile(original / name, run_dir / name)
        _link_or_copy(matrix, run_dir / 'job.dat.mat')
        backend = la_backend.MsieveLanczosBackend(
            executable,
            n,
            threads=threads,
            skip_matbuild=True,
            allow_resume=False,
            timeout=timeout,
        )
        solve_res = backend.solve(
            run_dir / 'job.dat.mat',
            run_dir / 'job.dat.dep',
            workdir=run_dir,
            logfile=run_dir / 'la.log',
        )
        msieve_la_runs.append(solve_res.to_dict())
    result['msieve_la_runs'] = _summarize_la_runs(msieve_la_runs)
    if msieve_la_runs:
        result['msieve_la_seconds'] = result['msieve_la_runs']['wall_seconds']['median']
        rss_stats = result['msieve_la_runs']['peak_rss_bytes']
        result['msieve_la_peak_rss_bytes'] = rss_stats['median'] if rss_stats else None

    # Repeated same-matrix CADO BWC runs on the identical transposed matrix.bin.
    cado_bwc_runs = []
    last_cado_dep = None
    for run_idx in range(1, la_runs + 1):
        bwc_dir = trial / f'cado-bwc-run-{run_idx}'
        bwc_dir.mkdir(parents=True)
        for suffix in ('.bin', '.rw.bin', '.cw.bin'):
            _link_or_copy(trial / f'matrix{suffix}', bwc_dir / f'matrix{suffix}')
        bwc_dep = bwc_dir / 'W.sols0-64'
        backend = la_backend.CadoBwcBackend(
            image=image,
            threads=threads,
            timeout=timeout,
            seed=42,
        )
        solve_res = backend.solve(
            matrix,
            bwc_dep,
            workdir=bwc_dir,
            logfile=bwc_dir / 'bwc.log',
            matrix_bin=bwc_dir / 'matrix.bin',
            export_info=result,
        )
        cado_bwc_runs.append(solve_res.to_dict())
        last_cado_dep = bwc_dep

    result['cado_bwc_runs'] = _summarize_la_runs(cado_bwc_runs)
    result['cado_la_seconds'] = result['cado_bwc_runs']['wall_seconds']['median']
    cado_rss_stats = result['cado_bwc_runs']['peak_rss_bytes']
    result['cado_la_peak_rss_bytes'] = cado_rss_stats['median'] if cado_rss_stats else None
    result['cado_dependencies'] = verify_dependencies(matrix, last_cado_dep)

    # Separate sqrt trial with relative paths & cwd=trial leaves original Msieve state intact.
    sqrt_dir = trial / 'cado-sqrt'
    sqrt_res = _run_msieve_sqrt_trial(
        original, sqrt_dir, last_cado_dep, executable, threads, n, timeout
    )
    result.update(sqrt_res)
    if not result['product_verified']:
        raise ValueError('CADO dependencies did not produce verified factors')

    # Optional Cognition GPU LA on the identical transposed matrix.bin.
    if cognition_image:
        cog_dir = trial / 'cognition-bwc'
        cog_dir.mkdir(parents=True)
        for suffix in ('.bin', '.rw.bin', '.cw.bin'):
            _link_or_copy(trial / f'matrix{suffix}', cog_dir / f'matrix{suffix}')
        cog_dep = cog_dir / 'W.sols0-64'
        try:
            cog_backend = la_backend.CadoBwcBackend(
                image=cognition_image,
                threads=threads,
                timeout=timeout,
                seed=42,
                bwc_path='/usr/local/bin/cognition-bwc',
                extra_docker_args=['--gpus', 'all'],
            )
            cog_res = cog_backend.solve(
                matrix,
                cog_dep,
                workdir=cog_dir,
                logfile=cog_dir / 'cognition-bwc.log',
                matrix_bin=cog_dir / 'matrix.bin',
                export_info=result,
            )
            cog_entry = cog_res.to_dict()
            cog_sqrt = _run_msieve_sqrt_trial(
                original, trial / 'cognition-sqrt', cog_dep, executable, threads, n, timeout
            )
            cog_entry.update(cog_sqrt)
            result['cognition'] = cog_entry
        except BaseException as error:
            result['cognition'] = {
                'backend': 'cognition_bwc',
                'product_verified': False,
                'error': f'{type(error).__name__}: {error}',
            }

    return result


def cado_metrics(directory):
    directory = Path(directory)
    text = (directory / 'finish.log').read_text(encoding='utf-8', errors='replace')
    phases = {}
    for name, cpu, wall in re.findall(r'Total cpu/real time for (\w+): ([\d.e+-]+)/([\d.e+-]+)', text):
        phases[name] = dict(cpu_seconds=float(cpu), wall_seconds=float(wall))
    for name, wall in re.findall(r'Total real time for (\w+): ([\d.e+-]+)', text):
        phases[name] = dict(wall_seconds=float(wall))
    result = dict(phases=phases)
    sparse = directory / 'cado/gnfs.sparse.bin'
    if sparse.is_file():
        rw_path = sparse.with_suffix('.rw.bin')
        cw_path = sparse.with_suffix('.cw.bin')
        with rw_path.open('rb') as source:
            weights = words(source, rw_path.stat().st_size // 4)
        sparse_nnz = int(sum(weights))
        mat_info = dict(
            rows=len(weights),
            cols=cw_path.stat().st_size // 4,
            nnz=sparse_nnz,
            sha256=digest(sparse),
        )
        dense = directory / 'cado/gnfs.dense.bin'
        if dense.is_file():
            dense_info = dict(bytes=dense.stat().st_size, sha256=digest(dense))
            dense_rw = dense.with_suffix('.rw.bin')
            dense_cw = dense.with_suffix('.cw.bin')
            if dense_rw.is_file():
                with dense_rw.open('rb') as source:
                    dweights = words(source, dense_rw.stat().st_size // 4)
                dense_info['rows'] = len(dweights)
                dense_info['nnz'] = int(sum(dweights))
                mat_info['total_nnz'] = sparse_nnz + dense_info['nnz']
            if dense_cw.is_file():
                dense_info['cols'] = dense_cw.stat().st_size // 4
            mat_info['dense'] = dense_info
        result['matrix'] = mat_info
    return result


def _max_phase_rss(msieve_summary, phase):
    records = (msieve_summary.get('phases') or {}).get(phase) or []
    vals = [r.get('peak_rss_bytes') for r in records if isinstance(r, dict) and r.get('peak_rss_bytes') is not None]
    return max(vals) if vals else None


def _update_stage_disk(result, output):
    result['stage_disk_bytes'] = {
        'canonical_dat_bytes': _file_size(output / 'canonical.dat'),
        'cado_relations_gz_bytes': _file_size(output / 'cado-reference/relations.gz'),
        'msieve_dir_bytes': _dir_size(output / 'msieve'),
        'cado_dir_bytes': _dir_size(output / 'cado-reference'),
        'same_matrix_dir_bytes': _dir_size(output / 'same-matrix'),
        'total_output_dir_bytes': _dir_size(output),
    }


def _seed_msieve_job_dat(store, canonical_dat, msieve_dir, n, canonical_sha):
    """Copy canonical.dat to msieve/job.dat and sync ExactRelationStore export metadata
    so msieve.postprocess avoids re-scanning SQLite while keeping canonical.dat immutable.
    """
    msieve_dir.mkdir(exist_ok=True)
    target = msieve_dir / 'job.dat'
    shutil.copyfile(canonical_dat, target)
    store._set_export_meta(target, n, canonical_dat.stat().st_size, canonical_sha)
    with store.db:
        store.db.execute('DELETE FROM pending_export')


def compare(args):
    began = time.monotonic()
    output = args.output_dir.resolve()
    resume = bool(getattr(args, 'resume', False))
    la_runs = int(getattr(args, 'la_runs', 1))
    same_matrix_timeout = getattr(args, 'same_matrix_timeout', None) or args.cado_timeout
    cognition_image = getattr(args, 'cognition_image', None)

    job = finish.read_job(args.relation_dir, args.poly_file)
    poly_sha = digest(args.poly_file)
    comp_json = output / 'comparison.json'

    if resume and output.exists():
        if not comp_json.is_file():
            raise ValueError(f'--resume requires existing {comp_json}')
        result = json.loads(comp_json.read_text(encoding='utf-8'))
        saved_job = directory_job(output)
        if saved_job.get('manifest') != job['manifest'] or result.get('polynomial_sha256') != poly_sha:
            raise ValueError('--resume output directory belongs to a different job or polynomial')
        saved_canonical_sha = result.get('canonical_relations_sha256')
        canonical_dat = output / 'canonical.dat'
        if saved_canonical_sha and (not canonical_dat.is_file() or digest(canonical_dat) != saved_canonical_sha):
            raise ValueError('--resume canonical.dat is missing or SHA-256 mismatch')
        result['resumed'] = True
        result.pop('error', None)
    else:
        output.mkdir(parents=True, exist_ok=False)
        finish.atomic_json(output / 'comparison-job.json', job)
        result = dict(
            n=str(job['n']),
            digits=len(str(job['n'])),
            threads=args.threads,
            la_runs=la_runs,
            complete=False,
            resumed=False,
            polynomial_sha256=poly_sha,
            stage_timings={},
            stage_rss_bytes={},
            stage_disk_bytes={},
        )

    stage_timings = result.setdefault('stage_timings', {})
    stage_rss = result.setdefault('stage_rss_bytes', {})

    try:
        if 'cado_image_id' not in result:
            result['cado_image_id'] = subprocess.check_output(
                ['docker', 'image', 'inspect', '--format', '{{.Id}}', args.image], text=True).strip()
        if 'cado_revision' not in result:
            result['cado_revision'] = subprocess.check_output(
                ['docker', 'run', '--rm', '--entrypoint', 'git', args.image,
                 '-C', '/cado', 'rev-parse', 'HEAD'], text=True).strip()
        result['msieve_binary_sha256'] = digest(args.msieve_binary)
        if cognition_image:
            result['cognition_image_id'] = subprocess.check_output(
                ['docker', 'image', 'inspect', '--format', '{{.Id}}', cognition_image], text=True).strip()

        canonical_dat = output / 'canonical.dat'
        have_canonical = (
            resume and
            bool(result.get('canonical_relations_sha256')) and
            canonical_dat.is_file() and
            digest(canonical_dat) == result['canonical_relations_sha256']
        )

        if not have_canonical:
            prep_timings = {}
            finish.prepare(args.relation_dir, output, job, threads=args.threads, timings=prep_timings)
            stage_timings['prepare_seconds'] = prep_timings.get('prepare_seconds', 0.0)
            stage_timings['shard_scan_seconds'] = prep_timings.get('shard_scan_seconds', 0.0)
            stage_timings['import_seconds'] = prep_timings.get('import_seconds', 0.0)
            stage_rss['prepare_peak_rss_bytes'] = la_backend.current_peak_rss_bytes()

            store = msieve.ExactRelationStore(output, job['manifest'])
            try:
                t_dedup = time.perf_counter()
                result['relations'] = store.update(threads=args.threads)
                stage_timings['dedup_seconds'] = time.perf_counter() - t_dedup
                stage_rss['dedup_peak_rss_bytes'] = la_backend.current_peak_rss_bytes()

                t_export = time.perf_counter()
                store.publish(canonical_dat, job['n'])
                stage_timings['canonical_export_seconds'] = time.perf_counter() - t_export
                canonical_sha = digest(canonical_dat)
                result['canonical_relations_sha256'] = canonical_sha

                # Pre-populate msieve/job.dat from canonical.dat to avoid double SQLite export.
                _seed_msieve_job_dat(store, canonical_dat, output / 'msieve', job['n'], canonical_sha)
            finally:
                store.close()
            _update_stage_disk(result, output)
            finish.atomic_json(comp_json, result)

        # Both engines receive precisely this sorted unique input (no CPU top-up).
        cado = output / 'cado-reference'
        cado_gz = cado / 'relations.gz'
        if not (resume and cado_gz.is_file() and (cado / 'relations.list').is_file()):
            cado.mkdir(exist_ok=True)
            shutil.copyfile(args.poly_file, cado / 'job.poly')
            t_gzip = time.perf_counter()
            with canonical_dat.open('rb') as source, gzip.open(cado_gz, 'wb', compresslevel=1) as dest:
                source.readline()  # Msieve's N header is not a CADO relation.
                shutil.copyfileobj(source, dest)
                dest.write(
                    f'# Total {result["relations"]["distinct_relations"]} reports [0.00s/r, 0.00r/sq]\n'
                    .encode('ascii')
                )
            stage_timings['cado_gzip_seconds'] = time.perf_counter() - t_gzip
            (cado / 'relations.list').write_text('/work/relations.gz\n', encoding='utf-8')
            _update_stage_disk(result, output)
            finish.atomic_json(comp_json, result)

        # Stage: Msieve full postprocess.
        msieve_done = bool(
            resume and isinstance(result.get('msieve'), dict) and
            result['msieve'].get('product_verified') and
            (output / 'msieve/job.dat.mat').is_file() and
            (output / 'msieve/job.dat.dep').is_file()
        )
        if msieve_done:
            more = False
        else:
            t_msieve = time.perf_counter()
            factors, more = msieve.postprocess(output, job, args.msieve_binary, args.threads)
            stage_timings['msieve_postprocess_seconds'] = time.perf_counter() - t_msieve
            result['msieve'] = json.loads((output / 'filtering.json').read_text(encoding='utf-8'))
            result['msieve']['factors'] = list(map(str, factors or []))
            stage_rss['msieve_filter_peak_rss_bytes'] = _max_phase_rss(result['msieve'], 'filter')
            stage_rss['msieve_la_peak_rss_bytes'] = _max_phase_rss(result['msieve'], 'la')
            stage_rss['msieve_sqrt_peak_rss_bytes'] = _max_phase_rss(result['msieve'], 'sqrt')
            _update_stage_disk(result, output)
            finish.atomic_json(comp_json, result)

        # Stage: CADO full postprocess (isolated so failure still allows same-matrix comparison).
        cado_done = bool(
            resume and isinstance(result.get('cado'), dict) and result['cado'].get('product_verified')
        )
        cado_more = False
        if not cado_done:
            opts = argparse.Namespace(
                work_dir=cado, image=args.image, threads=args.threads,
                gpu_binary=None, filter_only=True, cado_backend='cpu',
            )
            command = finish.cado_command(opts, job, max(job['B'], job.get('q_min', 0)))
            result['cado_command'] = command
            container_name = (
                command[command.index('--name') + 1]
                if command and command[0] == 'docker' and '--name' in command
                else None
            )
            timer = threading.Timer(args.cado_timeout, stop_container, args=(command,))
            timer.daemon = True
            timer.start()
            t_cado = time.perf_counter()
            poller = la_backend.DockerPeakMemoryPoller(container_name) if container_name else None
            try:
                if poller is not None:
                    poller.__enter__()
                cado_factors, cado_more = finish.run_cado(command, cado / 'finish.log', job['n'])
                result.pop('cado_error', None)
                result['cado'] = json.loads((cado / 'filtering.json').read_text(encoding='utf-8'))
                result['cado']['factors'] = list(map(str, cado_factors or []))
                result['cado'].update(cado_metrics(cado))
            except Exception as error:
                result['cado_error'] = f'{type(error).__name__}: {error}'
                cado_summary = {}
                if (cado / 'filtering.json').is_file():
                    try:
                        cado_summary = json.loads((cado / 'filtering.json').read_text(encoding='utf-8'))
                    except ValueError:
                        cado_summary = {}
                cado_summary.setdefault('product_verified', False)
                if (cado / 'finish.log').is_file():
                    try:
                        cado_summary.update(cado_metrics(cado))
                    except Exception:
                        pass
                result['cado'] = cado_summary
            finally:
                timer.cancel()
                if poller is not None:
                    poller.__exit__(None, None, None)
                    peak = poller.peak_bytes
                    if isinstance(result.get('cado'), dict):
                        result['cado']['peak_rss_bytes'] = peak
                    stage_rss['cado_postprocess_peak_rss_bytes'] = peak
                stage_timings['cado_postprocess_seconds'] = time.perf_counter() - t_cado
            _update_stage_disk(result, output)
            finish.atomic_json(comp_json, result)

        # Stage: Same-matrix LA comparison (runs whenever Msieve succeeded, even if CADO failed!).
        if not more:
            same_done = bool(
                resume and isinstance(result.get('same_matrix'), dict) and
                result['same_matrix'].get('product_verified') and
                (not cognition_image or isinstance(result['same_matrix'].get('cognition'), dict))
            )
            if not same_done:
                same_res = compare_matrix(
                    output,
                    args.msieve_binary,
                    args.image,
                    args.threads,
                    same_matrix_timeout,
                    la_runs=la_runs,
                    cognition_image=cognition_image,
                )
                result['same_matrix'] = same_res
                stage_timings['same_matrix_export_seconds'] = same_res.get('export_seconds')
                stage_timings['same_matrix_bwc_seconds'] = same_res.get('cado_la_seconds')
                stage_timings['same_matrix_sqrt_seconds'] = same_res.get('sqrt_seconds')
                stage_rss['same_matrix_msieve_la_peak_rss_bytes'] = same_res.get('msieve_la_peak_rss_bytes')
                stage_rss['same_matrix_cado_bwc_peak_rss_bytes'] = same_res.get('cado_la_peak_rss_bytes')
                stage_rss['same_matrix_sqrt_peak_rss_bytes'] = same_res.get('sqrt_peak_rss_bytes')
            result['complete'] = bool(
                not cado_more and
                not result.get('cado_error') and
                result['msieve'].get('product_verified') and
                result.get('cado', {}).get('product_verified') and
                result['same_matrix'].get('product_verified')
            )
        _update_stage_disk(result, output)
        return result
    except BaseException as error:
        result['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        result['wall_seconds'] = time.monotonic() - began
        _update_stage_disk(result, output)
        finish.atomic_json(comp_json, result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--relation-dir', type=Path, required=True)
    parser.add_argument('--poly-file', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True, help='new directory (or existing with --resume)')
    parser.add_argument('--msieve-binary', type=Path, required=True)
    parser.add_argument('--image', default='cado-nfs-local')
    parser.add_argument('--cognition-image', default=None,
                        help='optional Cognition GPU LA Docker image for identical-matrix trial')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--la-runs', type=int, default=1,
                        help='repeat same-matrix LA N times and report median/min/max (default 1)')
    parser.add_argument('--cado-timeout', type=int, default=600,
                        help='seconds per CADO trial (default 600)')
    parser.add_argument('--same-matrix-timeout', type=int, default=None,
                        help='seconds per same-matrix LA/sqrt trial (default: --cado-timeout)')
    parser.add_argument('--resume', action='store_true',
                        help='resume an existing --output-dir if canonical.dat SHA-256 matches')
    args = parser.parse_args(argv)
    if args.threads < 1 or args.cado_timeout < 1 or args.la_runs < 1:
        parser.error('--threads, --cado-timeout, and --la-runs must be positive')
    if args.same_matrix_timeout is not None and args.same_matrix_timeout < 1:
        parser.error('--same-matrix-timeout must be positive')
    args.msieve_binary = args.msieve_binary.resolve()
    result = compare(args)
    print(json.dumps(result, indent=2))
    return 0 if result['complete'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
