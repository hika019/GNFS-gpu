"""--exact-audit of one RSA-129 S3-geometry tile (B=6M, lp=2^28, k=2, q 1000000..1003000, q-tiles 8, tile 0), time-boxed.
Samples peak RSS, CPU time and the GPU memory in use (nvidia-smi, whole device) every second; at the timeout the
process is killed and that moment is the stopping point.
Usage: py -I exact_audit.py BINARY OUTDIR HEIGHT [TIMEOUT_SECONDS] [WIDTH] [FLAG=--exact-audit] [Q_TILES=8]
(16K region: HEIGHT 8192, WIDTH 16384, Q_TILES 2; FLAG --audit runs the CPU reference sieve instead of the exact trial division)"""
import ctypes, hashlib, json, re, subprocess, sys, time
from pathlib import Path

N = '114381625757888867669235779976146612010218296721242362562561842935706935245733897830597123563958705058989075147599290026879543541'
binary, out, height = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), sys.argv[3]
timeout = float(sys.argv[4]) if len(sys.argv) > 4 else 0
width = sys.argv[5] if len(sys.argv) > 5 else '8192'
flag = sys.argv[6] if len(sys.argv) > 6 else '--exact-audit'
qtiles = sys.argv[7] if len(sys.argv) > 7 else '8'
out.mkdir(parents=True)
args = [str(binary), N, '--poly-file', str(Path('polys/rsa129.poly').resolve()), '--B', '6000000', '--lp', '268435456', '--k', '2', '--q-min', '1000000', '--q-max', '1003000',
        '--width', width, '--height', height, '--q-tiles', qtiles, '--tiles', '1', flag, '--log-every', '1', '--relation-dir', str(out / 'rels')]


class C(ctypes.Structure):
    _fields_ = [(n, ctypes.c_size_t) for n in ('cb', 'pf', 'peak', 'ws', 'a', 'b', 'c', 'd', 'e', 'f')]


def smi():
    return int(subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.strip())


def cpu_seconds(h):
    t = [ctypes.c_ulonglong() for _ in range(4)]
    ctypes.windll.kernel32.GetProcessTimes(ctypes.c_void_p(h), *[ctypes.byref(x) for x in t])
    return (t[2].value + t[3].value) / 1e7


base = smi(); peak_v = base; rss = 0; timed_out = False; cpu = 0.0
start = time.perf_counter()
with open(out / 'stdout.log', 'wb') as so, open(out / 'stderr.log', 'wb') as se:
    p = subprocess.Popen(args, stdout=so, stderr=se)
    while p.poll() is None:
        c = C(); c.cb = ctypes.sizeof(C)
        if ctypes.windll.kernel32.K32GetProcessMemoryInfo(ctypes.c_void_p(int(p._handle)), ctypes.byref(c), c.cb): rss = max(rss, c.peak)
        cpu = cpu_seconds(int(p._handle)); peak_v = max(peak_v, smi())
        if timeout and time.perf_counter() - start >= timeout:
            timed_out = True; p.kill(); break
        time.sleep(1)
    p.wait()
elapsed = time.perf_counter() - start
log = (out / 'stderr.log').read_text(encoding='utf-8', errors='replace')
res = {'binary_sha256': hashlib.sha256(binary.read_bytes()).hexdigest(), 'arguments': args[1:], 'timed_out': timed_out, 'timeout_seconds': timeout, 'elapsed_seconds': round(elapsed, 2),
       'exit_code': None if timed_out else p.returncode, 'peak_rss_bytes': rss, 'process_cpu_seconds_last_sample': round(cpu, 1), 'gpu_memory_used_mib_baseline_before_start': base, 'gpu_memory_used_mib_peak_whole_device': peak_v,
       'exact_audit_lines': re.findall(r'exact_audit[^\r\n]*', log), 'gpu_memory': re.findall(r'gpu_memory[^\r\n]*', log), 'stderr_tail': log.splitlines()[-4:]}
(out / 'result.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
print(json.dumps(res, indent=1))
