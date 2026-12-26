"""Native Msieve and bounded CADO polynomial selection with independent Murphy E scoring.

Common Murphy E Evaluator vs Msieve / CADO conventions:
- `score_polynomial` evaluates `murphy_E_common` over the actual job bounds
  `(bf, bg, area)` using radial midpoint quadrature on `theta in (0, pi)` with
  exact skewed radial L2 norm (`compute_log_norm`), independent Dickman's rho
  (`dickman_rho`), and Kleinjung/Murphy root property (`compute_alpha`, including
  affine, Hensel-lifted multiple, and projective roots up to `alpha_bound=2000`).
- Msieve's internal combined score `e` uses fixed reference parameters
  `Bf=5e6, Bg=1e7, area=1e16` regardless of input size (`gnfs/poly/size_score.c`),
  so its raw magnitude is not directly comparable across different job bounds.
- CADO-NFS `polyselect_ropt` evaluates `MurphyE(Bf=lp, Bg=lp, area=w*h*q)` on
  the job's actual parameters; `score_polynomial` applies the same job-specific
  `(bf, bg, area)` to candidates from both backends for apples-to-apples ranking.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import uuid

from .bench import peak_rss
from .finish import _measure_dir_bytes, atomic_json, log_message

_STAGE_PEAK_RSS_BYTES = {}
_DOCKER_MEM_RE = re.compile(r'^\s*([0-9]+(?:\.[0-9]+)?)\s*([KMGT]?i?B)\b', re.I)
_MEM_MULTIPLIERS = {
    'b': 1,
    'kb': 1000,
    'kib': 1024,
    'mb': 1000 ** 2,
    'mib': 1024 ** 2,
    'gb': 1000 ** 3,
    'gib': 1024 ** 3,
    'tb': 1000 ** 4,
    'tib': 1024 ** 4,
}

CADO_DIFF_NOTES = (
    'murphy_E_common evaluates radial Murphy E on the job-specific (bf, bg, area) '
    'with pure-Python Dickman rho and alpha (affine + Hensel multiple + projective '
    'roots up to B=2000). Msieve internal e uses fixed Bf=5e6, Bg=1e7, area=1e16; '
    'CADO polyselect_ropt uses job-specific Bf=lp, Bg=lp, area=width*height*q.'
)

# ---------------------------------------------------------------------------
# Pure-Python Dickman rho, alpha, skewed L2 norm, and Common Murphy E
# ---------------------------------------------------------------------------

_DICKMAN_MAX_U = 30
_DICKMAN_SERIES = None
_DICKMAN_TAIL_SCALE = None
_PRIME_CACHE_BOUND = 0
_PRIME_CACHE = []
_RADIAL_WEIGHTS_CACHE = {}


def _init_dickman_series():
    """Precompute Patterson-Rumsey / Bach-Peralta power series for rho(u) on [2, 30]."""
    global _DICKMAN_SERIES, _DICKMAN_TAIL_SCALE
    if _DICKMAN_SERIES is not None:
        return
    max_coeffs = 55
    series = {}
    last = [0.0] * max_coeffs
    last[0] = 1.0 - math.log(2.0)
    t = 0.5
    for j in range(1, max_coeffs):
        last[j] = t / j
        t *= 0.5
    series[2] = tuple(last)
    for i in range(3, _DICKMAN_MAX_U + 1):
        recip = 1.0 / i
        new = [0.0] * max_coeffs
        total = 0.0
        for j in range(max_coeffs - 1, 0, -1):
            s = 0.0
            tk = recip / j
            for k in range(j - 1, -1, -1):
                s += tk * last[k]
                tk *= recip
            new[j] = s
            total += s / (j + 1)
        new[0] = total / (i - 1)
        last = new
        series[i] = tuple(last)
    _DICKMAN_SERIES = series
    u0 = float(_DICKMAN_MAX_U)
    asymp_u0 = math.exp(-u0 * (math.log(u0) + math.log(math.log(u0)) - 1.0))
    _DICKMAN_TAIL_SCALE = series[_DICKMAN_MAX_U][0] / asymp_u0 if asymp_u0 > 0.0 else 0.0


def dickman_rho(u: float) -> float:
    """Evaluate Dickman's rho(u) to double precision for u <= 30, with smooth tail."""
    u = float(u)
    if math.isnan(u):
        raise ValueError('dickman_rho argument must not be NaN')
    if u <= 1.0:
        return 1.0
    if u <= 2.0:
        return 1.0 - math.log(u)
    if math.isinf(u):
        return 0.0
    if _DICKMAN_SERIES is None:
        _init_dickman_series()
    if u <= _DICKMAN_MAX_U:
        i = math.ceil(u)
        xi = i - u
        coeffs = _DICKMAN_SERIES[i]
        total = coeffs[0]
        if xi == 0.0:
            return total
        term = xi
        for c in coeffs[1:]:
            inc = term * c
            total += inc
            if inc <= total * 1e-16:
                break
            term *= xi
        return total
    # Smooth continuous asymptotic tail for u > _DICKMAN_MAX_U.
    expo = -u * (math.log(u) + math.log(math.log(u)) - 1.0)
    if expo < -745.0:
        return 0.0
    return _DICKMAN_TAIL_SCALE * math.exp(expo)


def _primes_up_to(bound: int) -> list[int]:
    global _PRIME_CACHE_BOUND, _PRIME_CACHE
    bound = int(bound)
    if bound < 2:
        return []
    if bound <= _PRIME_CACHE_BOUND:
        # Binary-like slice via fast scan from cached list.
        lo, hi = 0, len(_PRIME_CACHE)
        while lo < hi:
            mid = (lo + hi) // 2
            if _PRIME_CACHE[mid] <= bound:
                lo = mid + 1
            else:
                hi = mid
        return _PRIME_CACHE[:lo]
    sieve = bytearray(b'\x01') * (bound + 1)
    sieve[0] = sieve[1] = 0
    for p in range(2, math.isqrt(bound) + 1):
        if sieve[p]:
            sieve[p * p:bound + 1:p] = bytearray(len(range(p * p, bound + 1, p)))
    primes = [i for i, flag in enumerate(sieve) if flag]
    _PRIME_CACHE_BOUND = bound
    _PRIME_CACHE = primes
    return primes


def _poly_trim_mod(poly: list[int], p: int) -> list[int]:
    res = [c % p for c in poly]
    while res and res[-1] == 0:
        res.pop()
    return res


def _poly_mod(a: list[int], b: list[int], p: int) -> list[int]:
    a = list(a)
    while a and a[-1] == 0:
        a.pop()
    deg_b = len(b) - 1
    inv_lead = pow(b[-1], -1, p)
    while len(a) - 1 >= deg_b and a:
        shift = len(a) - 1 - deg_b
        factor = (a[-1] * inv_lead) % p
        a.pop()
        for i in range(deg_b):
            a[shift + i] = (a[shift + i] - factor * b[i]) % p
        while a and a[-1] == 0:
            a.pop()
    return a


def _poly_mul_mod(a: list[int], b: list[int], mod_poly: list[int], p: int) -> list[int]:
    if not a or not b:
        return []
    out = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                if bj:
                    out[i + j] = (out[i + j] + ai * bj) % p
    return _poly_mod(out, mod_poly, p)


def _poly_gcd_mod(a: list[int], b: list[int], p: int) -> list[int]:
    while b:
        a, b = b, _poly_mod(a, b, p)
    return a


def _count_affine_roots_mod_p(coeffs: list[int], p: int) -> int:
    """Count distinct affine roots of f(x) == 0 (mod p) via deg(gcd(x^p - x, f(x)))."""
    f = _poly_trim_mod(coeffs, p)
    if not f:
        return p
    deg = len(f) - 1
    if deg == 0:
        return 0
    if deg == 1:
        return 1
    # Compute x^p mod f(x) in GF(p)[x] by binary exponentiation.
    res = [1]
    base = [0, 1]  # x
    exp = p
    while exp > 0:
        if exp & 1:
            res = _poly_mul_mod(res, base, f, p)
        exp >>= 1
        if exp:
            base = _poly_mul_mod(base, base, f, p)
    # Subtract x: res = x^p - x mod f
    if len(res) < 2:
        res += [0] * (2 - len(res))
    res[1] = (res[1] - 1) % p
    while res and res[-1] == 0:
        res.pop()
    if not res:
        # f divides x^p - x: distinct roots count equals degree of squarefree part.
        # Compute f / gcd(f, f')
        df = [(i * f[i]) % p for i in range(1, len(f))]
        while df and df[-1] == 0:
            df.pop()
        if not df:
            return deg
        g = _poly_gcd_mod(f, df, p)
        return deg - (len(g) - 1)
    g = _poly_gcd_mod(f, res, p)
    return max(0, len(g) - 1)


def _hensel_root_freq(coeffs: list[int], initial_root: int, p: int,
                      reversed_poly: bool = False, max_pk: int = 65000) -> float:
    """Hensel-lift a multiple or projective root mod p^k (matches Msieve root_score.c)."""
    poly = list(reversed(coeffs)) if reversed_poly else list(coeffs)
    max_power = 1
    power = p
    while power * p <= max_pk:
        power *= p
        max_power += 1
    deg = len(poly) - 1
    c_top = [c % power for c in poly]
    while deg > 0 and c_top[deg] == 0:
        deg -= 1
    roots = [initial_root]
    cur_power = p
    contrib = 1.0 / p
    root_cap = 200
    for _ in range(2, max_power + 1):
        next_power = cur_power * p
        new_roots = []
        for r in roots:
            val = c_top[deg] % next_power
            dval = 0
            for k in range(deg, 0, -1):
                dval = (dval * r + val) % p
                val = (val * r + c_top[k - 1]) % next_power
            if dval != 0:
                q = (val // cur_power) % p
                t = (-q * pow(dval, -1, p)) % p
                if len(new_roots) < root_cap:
                    new_roots.append(r + t * cur_power)
            elif val == 0:
                for t in range(p):
                    if len(new_roots) >= root_cap:
                        break
                    new_roots.append(r + t * cur_power)
        if not new_roots:
            break
        contrib += len(new_roots) / next_power
        roots = new_roots
        cur_power = next_power
    return contrib * p / (p + 1)


def compute_alpha(coeffs: list[int], bound: int = 2000) -> float:
    """Compute Kleinjung/Murphy root property alpha(F, B).

    Negative alpha indicates better smoothability than random integers of the
    same size. Includes affine roots, Hensel-lifted multiple roots, and
    projective roots (p | c_d) for primes p <= bound.
    """
    c = [int(x) for x in coeffs]
    while len(c) > 1 and c[-1] == 0:
        c.pop()
    deg = len(c) - 1
    if deg < 1 or bound < 2:
        return 0.0
    primes = _primes_up_to(bound)
    if deg == 1:
        # Primitive linear polynomial has exactly 1 simple root mod every prime.
        return sum(math.log(p) / (p * p - 1) for p in primes)
    small_cutoff = min(100, bound)
    root_score = 0.0
    for p in primes:
        log_p = math.log(p)
        if p <= small_cutoff:
            cp = [x % p for x in c]
            contrib = 1.0 / (p - 1)
            ordinary = 0
            for r in range(p):
                val = cp[deg]
                dval = 0
                for k in range(deg, 0, -1):
                    dval = (dval * r + val) % p
                    val = (val * r + cp[k - 1]) % p
                if val == 0:
                    if dval != 0:
                        ordinary += 1
                    else:
                        contrib -= _hensel_root_freq(c, r, p, reversed_poly=False)
            if cp[deg] == 0:
                contrib -= _hensel_root_freq(c, 0, p, reversed_poly=True)
            root_score += log_p * (contrib - ordinary * p / (p * p - 1))
        else:
            num_roots = _count_affine_roots_mod_p(c, p)
            if c[deg] % p == 0:
                num_roots += 1
            root_score += log_p * (1.0 / (p - 1) - num_roots * p / (p * p - 1))
    return root_score


def _radial_weights(degree: int) -> tuple[float, ...]:
    weights = _RADIAL_WEIGHTS_CACHE.get(degree)
    if weights is not None:
        return weights
    denom_base = (4 ** degree) * math.factorial(degree)
    out = []
    for m in range(degree + 1):
        n = degree - m
        num = math.factorial(2 * m) * math.factorial(2 * n)
        den = denom_base * math.factorial(m) * math.factorial(n)
        out.append(num / den)
    weights = tuple(out)
    _RADIAL_WEIGHTS_CACHE[degree] = weights
    return weights


def compute_log_norm(coeffs: list[int], skew: float) -> float:
    """Compute log of skewed radial L2 norm of homogeneous F(x, y) on the unit disk."""
    skew = float(skew)
    if not math.isfinite(skew) or skew <= 0.0:
        raise ValueError('skew must be positive and finite')
    c = [int(x) for x in coeffs]
    while len(c) > 1 and c[-1] == 0:
        c.pop()
    if not c or all(x == 0 for x in c):
        raise ValueError('polynomial coefficients must be nonzero')
    d = len(c) - 1
    if d == 0:
        return math.log(abs(c[0]))
    log_s = math.log(skew)
    log_terms = [
        math.log(abs(ci)) + (i - 0.5 * d) * log_s
        for i, ci in enumerate(c) if ci != 0
    ]
    scale = max(log_terms)
    b = [
        0.0 if ci == 0 else math.copysign(
            math.exp(math.log(abs(ci)) + (i - 0.5 * d) * log_s - scale), ci
        )
        for i, ci in enumerate(c)
    ]
    weights = _radial_weights(d)
    mean_sq = 0.0
    for i in range(d + 1):
        bi = b[i]
        if bi == 0.0:
            continue
        for j in range(d + 1):
            if (i + j) & 1:
                continue
            bj = b[j]
            if bj == 0.0:
                continue
            mean_sq += bi * bj * weights[(i + j) // 2]
    disk_sq = max(mean_sq / (d + 1), 1e-300)
    return scale + 0.5 * math.log(disk_sq)


def optimize_skew(coeffs: list[int]) -> float:
    """1D log-grid + golden-section search minimizing the skewed L2 norm."""
    c = [int(x) for x in coeffs]
    while len(c) > 1 and c[-1] == 0:
        c.pop()
    d = len(c) - 1
    if d < 1 or all(x == 0 for x in c):
        return 1.0
    if c[0] != 0 and c[d] != 0:
        u0 = (math.log(abs(c[0])) - math.log(abs(c[d]))) / d
    else:
        u0 = 0.0
    # Coarse log-grid bracket around u0.
    grid = [u0 - 20.0 + 0.5 * k for k in range(81)]
    vals = [compute_log_norm(c, math.exp(u)) for u in grid]
    best_idx = min(range(len(grid)), key=vals.__getitem__)
    lo = grid[max(0, best_idx - 1)]
    hi = grid[min(len(grid) - 1, best_idx + 1)]
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    inv_phi2 = (3.0 - math.sqrt(5.0)) / 2.0
    x1 = lo + inv_phi2 * (hi - lo)
    x2 = lo + inv_phi * (hi - lo)
    f1 = compute_log_norm(c, math.exp(x1))
    f2 = compute_log_norm(c, math.exp(x2))
    for _ in range(60):
        if f1 < f2:
            hi, x2, f2 = x2, x1, f1
            x1 = lo + inv_phi2 * (hi - lo)
            f1 = compute_log_norm(c, math.exp(x1))
        else:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + inv_phi * (hi - lo)
            f2 = compute_log_norm(c, math.exp(x2))
        if hi - lo < 1e-10:
            break
    return math.exp(0.5 * (lo + hi))


def _prepare_scaled_poly(coeffs: list[int]) -> tuple[float, list[float]]:
    c = [int(x) for x in coeffs]
    while len(c) > 1 and c[-1] == 0:
        c.pop()
    max_log = max(math.log(abs(x)) for x in c if x != 0)
    scaled = [
        0.0 if x == 0 else math.copysign(math.exp(math.log(abs(x)) - max_log), x)
        for x in c
    ]
    return max_log, scaled


def _log_abs_homog(max_log: float, scaled: list[float], x: float, y: float) -> float:
    """Overflow-safe log(|F(x, y)|) for homogeneous polynomial F."""
    d = len(scaled) - 1
    ax, ay = abs(x), abs(y)
    if ax == 0.0 and ay == 0.0:
        return 0.0
    if ax >= ay:
        r = y / x
        val = 0.0
        for coef in scaled:
            val = val * r + coef
        av = abs(val)
        if av == 0.0:
            return 0.0
        return max(0.0, max_log + d * math.log(ax) + math.log(av))
    r = x / y
    val = 0.0
    for coef in reversed(scaled):
        val = val * r + coef
    av = abs(val)
    if av == 0.0:
        return 0.0
    return max(0.0, max_log + d * math.log(ay) + math.log(av))


def score_polynomial(poly: dict, bf: float, bg: float, area: float, *,
                     alpha_bound: int = 2000) -> dict:
    """Evaluate independent common Murphy E and polynomial quality metrics.

    Integrates dickman_rho(u_r) * dickman_rho(u_a) / pi over theta in (0, pi)
    using midpoint quadrature at x = sqrt(area * skew) * cos(theta),
    y = sqrt(area / skew) * sin(theta).
    """
    bf = float(bf)
    bg = float(bg)
    area = float(area)
    if bf <= 1.0 or bg <= 1.0 or area <= 0.0:
        raise ValueError('bf and bg must exceed 1, and area must be positive')
    if 'Y0' not in poly or 'Y1' not in poly:
        raise ValueError('polynomial missing Y0/Y1')
    degrees = [int(k[1:]) for k in poly if re.fullmatch(r'c\d+', k)]
    if not degrees:
        raise ValueError('polynomial missing c0..cd coefficients')
    deg = max(degrees)
    coeffs = [int(poly.get(f'c{i}', 0)) for i in range(deg + 1)]
    rat_coeffs = [int(poly['Y0']), int(poly['Y1'])]
    raw_skew = poly.get('skew')
    if raw_skew is not None and math.isfinite(float(raw_skew)) and float(raw_skew) > 0.0:
        skew = float(raw_skew)
    else:
        skew = optimize_skew(coeffs)
    alpha_alg = compute_alpha(coeffs, bound=alpha_bound)
    alpha_rat = compute_alpha(rat_coeffs, bound=alpha_bound)
    log_norm = compute_log_norm(coeffs, skew)
    log_bf = math.log(bf)
    log_bg = math.log(bg)
    scale_x = math.sqrt(area * skew)
    scale_y = math.sqrt(area / skew)
    alg_max_log, alg_scaled = _prepare_scaled_poly(coeffs)
    rat_max_log, rat_scaled = _prepare_scaled_poly(rat_coeffs)
    samples = 512
    step = math.pi / samples
    total = 0.0
    for k in range(samples):
        theta = (k + 0.5) * step
        x = scale_x * math.cos(theta)
        y = scale_y * math.sin(theta)
        log_r = _log_abs_homog(rat_max_log, rat_scaled, x, y)
        log_a = _log_abs_homog(alg_max_log, alg_scaled, x, y)
        u_r = (log_r + alpha_rat) / log_bg
        u_a = (log_a + alpha_alg) / log_bf
        total += dickman_rho(u_r) * dickman_rho(u_a)
    murphy_e = total / samples
    return {
        'alpha_alg': float(alpha_alg),
        'alpha_rat': float(alpha_rat),
        'skew': float(skew),
        'log_norm': float(log_norm),
        'murphy_E_common': float(murphy_e),
        'bf': bf,
        'bg': bg,
        'area': area,
        'alpha_bound': int(alpha_bound),
    }


def _common_e_params(settings: dict) -> tuple[float, float, float]:
    bf = float(settings.get('lp_alg') or settings.get('lp') or (1 << int(settings.get('lpb1', 28))))
    bg = float(settings.get('lp_rat') or settings.get('lp') or (1 << int(settings.get('lpb0', 28))))
    width = int(settings.get('width', 1) or 1)
    height = int(settings.get('height', 1) or 1)
    q_factor = int(settings.get('q') or settings.get('q_min') or 1)
    area = float(max(1, width * height * q_factor))
    return bf, bg, area


# ---------------------------------------------------------------------------
# Docker memory helpers (used by CADO backend)
# ---------------------------------------------------------------------------

def parse_docker_mem_bytes(text):
    """Parse the usage side of `docker stats --format '{{.MemUsage}}'` into bytes."""
    if not text:
        return None
    head = str(text).split('/', 1)[0].strip()
    match = _DOCKER_MEM_RE.match(head)
    if not match:
        return None
    unit = match.group(2).lower()
    mult = _MEM_MULTIPLIERS.get(unit)
    if mult is None:
        return None
    return int(float(match.group(1)) * mult)


def _sample_docker_container_memory(container):
    """Read Linux cgroup peak memory inside a running container, falling back to `docker stats`."""
    try:
        out = subprocess.check_output(
            ['docker', 'exec', container, 'sh', '-c',
             'cat /sys/fs/cgroup/memory.peak 2>/dev/null || '
             'cat /sys/fs/cgroup/memory/memory.max_usage_in_bytes 2>/dev/null'],
            text=True, stderr=subprocess.DEVNULL, timeout=5,
        ).strip()
        if out.isdigit():
            val = int(out)
            if val > 0:
                return val
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        out = subprocess.check_output(
            ['docker', 'stats', '--no-stream', '--format', '{{.MemUsage}}', container],
            text=True, stderr=subprocess.DEVNULL, timeout=5,
        ).strip()
        return parse_docker_mem_bytes(out)
    except (OSError, subprocess.SubprocessError):
        return None


# ---------------------------------------------------------------------------
# Candidate validation, rendering, and parsing (CADO + Msieve .p / .fb)
# ---------------------------------------------------------------------------

def validate(poly, n):
    """Reject truncated, nonprimitive or wrong-N candidates before GPU use."""
    if poly.get('n') != n or not all(k in poly for k in ('Y0', 'Y1')):
        raise ValueError('polynomial N/Y0/Y1 mismatch')
    degrees = [int(k[1:]) for k in poly if re.fullmatch(r'c\d+', k)]
    if not degrees or not 3 <= max(degrees) <= 64:
        raise ValueError('unsupported polynomial degree')
    degree = max(degrees)
    c = [poly.get(f'c{i}', 0) for i in range(degree + 1)]
    y0, y1 = poly['Y0'], poly['Y1']
    if not c[-1] or math.gcd(*c) != 1 or math.gcd(y0, y1) != 1 or math.gcd(y1, n) != 1:
        raise ValueError('nonprimitive or noninvertible polynomial')
    if c[-1] < 0:
        c = [-x for x in c]
    if y1 < 0:
        y0, y1 = -y0, -y1
    root = -y0 * pow(y1, -1, n) % n
    value = 0
    for coefficient in reversed(c):
        value = (value * root + coefficient) % n
    if value:
        raise ValueError('polynomial pair has no common root modulo N')
    skew = poly.get('skew', 1.0)
    if not math.isfinite(skew) or skew <= 0:
        raise ValueError('invalid skew')
    return dict(n=n, Y0=y0, Y1=y1, skew=skew,
                **{f'c{i}': x for i, x in enumerate(c)},
                exp_E=poly.get('exp_E'), murphy_E=poly.get('murphy_E'))


def parse_candidates(text, n):
    candidates, current = [], None

    def append():
        if current:
            try:
                candidates.append(validate(current, n))
            except ValueError:
                pass  # The final candidate can be interrupted by the time limit.

    for line in text.splitlines():
        if re.match(r'\s*#\s*n:', line):
            append()
            current = None  # commented input/best summaries are not new results
            continue
        match = re.fullmatch(r'\s*(n|Y0|Y1|c\d+|skew):\s*([-+\d.eE]+)\s*', line)
        if match:
            key, value = match.groups()
            if key == 'n':
                append()
                current = {}
            if current is not None:
                current[key] = float(value) if key == 'skew' else int(value)
        elif current is not None:
            match = re.search(r'# exp_E\s+([\d.eE+-]+).*skew\s+([\d.eE+-]+)', line)
            if match:
                current['exp_E'], current['skew'] = map(float, match.groups())
            match = re.search(r'MurphyE.*\)\s*=\s*([\d.eE+-]+)', line)
            if match:
                current['murphy_E'] = float(match[1])
    append()
    # Output summaries can repeat a candidate. Deduplicate by its actual pair.
    unique = {}
    for poly in candidates:
        key = render(poly)
        if key not in unique or (poly['murphy_E'] or 0) > (unique[key]['murphy_E'] or 0):
            unique[key] = poly
    return list(unique.values())


_MSIEVE_P_HEADER_RE = re.compile(
    r'^\s*#\s*norm\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)'
    r'\s+alpha\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)'
    r'\s+e\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)'
    r'\s+rroots\s+(\d+)\s*$'
)


def parse_msieve_candidates(text, n):
    """Parse Msieve `.p` candidate file (`# norm ... alpha ... e ... rroots ...`)."""
    candidates, current, meta = [], None, {}

    def append():
        if current is None:
            return
        try:
            validated = validate(current, n)
        except ValueError:
            return
        validated['msieve_norm'] = meta.get('msieve_norm')
        validated['msieve_alpha'] = meta.get('msieve_alpha')
        validated['msieve_e'] = meta.get('msieve_e')
        validated['rroots'] = meta.get('rroots')
        candidates.append(validated)

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        header = _MSIEVE_P_HEADER_RE.match(line)
        if header:
            append()
            current = {'n': n}
            meta = {
                'msieve_norm': float(header.group(1)),
                'msieve_alpha': float(header.group(2)),
                'msieve_e': float(header.group(3)),
                'rroots': int(header.group(4)),
            }
            continue
        if line.startswith('#'):
            continue
        match = re.fullmatch(r'(n|Y0|Y1|c\d+|skew):\s*([-+\d.eE]+)', line)
        if not match:
            continue
        key, value = match.groups()
        if key == 'skew' and (current is None or 'Y0' in current or 'c0' in current):
            append()
            current = {'n': n}
            meta = {}
        elif current is None:
            current = {'n': n}
            meta = {}
        try:
            current[key] = float(value) if key == 'skew' else int(value)
        except ValueError:
            current = None
            meta = {}
    append()
    unique = {}
    for poly in candidates:
        key = render(poly)
        prev = unique.get(key)
        if prev is None or (poly.get('msieve_e') or -1.0) > (prev.get('msieve_e') or -1.0):
            unique[key] = poly
    return list(unique.values())


def parse_msieve_fb(text, n):
    """Parse Msieve `.fb` polynomial header (`N ...`, `SKEW ...`, `R0/R1`, `A0..Ad`)."""
    poly = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith('#'):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        tag, value = parts[0], parts[1]
        if tag == 'N':
            if 'n' in poly:
                break
            try:
                poly['n'] = int(value)
            except ValueError as err:
                raise ValueError('invalid N in Msieve .fb') from err
        elif tag == 'SKEW':
            try:
                poly['skew'] = float(value)
            except ValueError as err:
                raise ValueError('invalid SKEW in Msieve .fb') from err
        elif re.fullmatch(r'R\d+', tag):
            idx = int(tag[1:])
            if idx not in (0, 1):
                raise ValueError(f'unsupported rational polynomial term {tag}')
            try:
                poly[f'Y{idx}'] = int(value)
            except ValueError as err:
                raise ValueError(f'invalid {tag} in Msieve .fb') from err
        elif re.fullmatch(r'A\d+', tag):
            idx = int(tag[1:])
            try:
                poly[f'c{idx}'] = int(value)
            except ValueError as err:
                raise ValueError(f'invalid {tag} in Msieve .fb') from err
        elif tag in ('RFB', 'AFB', 'FAMAX', 'FRMAX', 'SALPMAX', 'SRLPMAX'):
            break
    return validate(poly, n)


def render(poly):
    keys = ['n', 'Y0', 'Y1', 'skew'] + sorted(
        (k for k in poly if re.fullmatch(r'c\d+', k)), key=lambda k: int(k[1:]))
    return ''.join(f'{key}: {poly[key]}\n' for key in keys)


# ---------------------------------------------------------------------------
# Msieve parameter planning & native Kleinjung polyselect backend
# ---------------------------------------------------------------------------

# Reference tables from Msieve gnfs/poly/poly_param.c (digits, stage1_norm, stage2_norm).
# The 125-digit deg-4 sentinel (1e99) is intentionally excluded so interpolation stays smooth.
_MSIEVE_TABLE_DEG4 = (
    (80.0, 3.00e13, 3.82e13),
    (85.0, 3.00e14, 7.64e13),
    (90.0, 2.50e15, 9.55e14),
    (92.0, 9.96e15, 9.31e13),
    (95.0, 2.92e16, 3.34e14),
    (100.0, 1.52e17, 2.16e15),
    (105.0, 8.97e17, 1.42e16),
    (110.0, 6.60e18, 5.73e16),
    (115.0, 1.00e19, 1.91e17),
    (120.0, 3.00e20, 9.55e17),
)

_MSIEVE_TABLE_DEG5 = (
    (100.0, 9.89e15, 3.91e12),
    (105.0, 4.60e16, 1.36e13),
    (110.0, 2.63e17, 7.56e13),
    (115.0, 1.50e18, 3.68e14),
    (120.0, 8.75e18, 1.80e15),
    (125.0, 4.99e19, 8.50e15),
    (130.0, 2.62e20, 3.96e16),
    (135.0, 1.04e21, 1.67e17),
    (140.0, 4.43e21, 7.67e17),
    (145.0, 1.77e22, 3.47e18),
    (150.0, 7.09e22, 1.57e19),
    (159.0, 2.00e24, 4.84e21),
    (165.0, 8.00e24, 4.20e22),
    (170.0, 5.00e25, 2.95e23),
    (175.0, 3.00e26, 1.66e24),
    (180.0, 1.80e27, 7.89e24),
    (185.0, 1.00e28, 4.08e25),
    (190.0, 6.00e28, 2.12e26),
    (197.0, 1.00e30, 9.85e27),
    (200.0, 3.10e30, 1.01e28),
    (205.0, 2.00e31, 4.65e28),
    (210.0, 1.00e32, 2.17e29),
    (215.0, 6.00e32, 9.65e29),
    (220.0, 2.40e33, 4.40e30),
)

_MSIEVE_TABLE_DEG6 = (
    (200.0, 1.00e26, 9.42e23),
    (205.0, 1.00e27, 7.60e24),
    (230.0, 3.00e29, 7.75e27),
    (235.0, 1.50e30, 1.67e28),
    (305.0, 1.00e40, 1.02e38),
    (310.0, 1.00e42, 8.20e39),
)

_MSIEVE_TABLES = {
    4: _MSIEVE_TABLE_DEG4,
    5: _MSIEVE_TABLE_DEG5,
    6: _MSIEVE_TABLE_DEG6,
}

# Conservative per-digit log10 slopes for downward extrapolation below table floor.
_DOWNWARD_LOG10_SLOPES = {
    4: (0.17, 0.16),
    5: (0.145, 0.135),
    6: (0.14, 0.14),
}


def _interp_msieve_norms(digits: float, degree: int) -> tuple[float, float]:
    table = _MSIEVE_TABLES[degree]
    d_min, s1_min, s2_min = table[0]
    d_max, s1_max, s2_max = table[-1]
    if digits < d_min:
        slope1, slope2 = _DOWNWARD_LOG10_SLOPES[degree]
        delta = d_min - digits
        # Extrapolate downward in log10 space with comfortable headroom, and
        # prevent stage2_norm from collapsing orders of magnitude below stage1.
        s1 = s1_min * (10.0 ** (-slope1 * delta)) * 1.8
        s2 = max(s2_min * (10.0 ** (-slope2 * delta)) * 2.0, s1 * 0.25)
        return max(s1, 1e6), max(s2, 1e6)
    if digits >= d_max:
        d_prev, s1_prev, s2_prev = table[-2]
        span = max(1.0, d_max - d_prev)
        k1 = (math.log(s1_max) - math.log(s1_prev)) / span
        k2 = (math.log(s2_max) - math.log(s2_prev)) / span
        delta = digits - d_max
        return s1_max * math.exp(k1 * delta) * 1.5, s2_max * math.exp(k2 * delta) * 1.5
    for idx in range(len(table) - 1):
        d0, a1, a2 = table[idx]
        d1, b1, b2 = table[idx + 1]
        if digits <= d1:
            t = (digits - d0) / (d1 - d0)
            s1 = math.exp(math.log(a1) * (1.0 - t) + math.log(b1) * t)
            s2 = math.exp(math.log(a2) * (1.0 - t) + math.log(b2) * t)
            return s1, s2
    return s1_max, s2_max


def msieve_poly_params(digits: float, degree: int | None, seconds: int, threads: int) -> dict:
    """Compute Msieve `-np` arguments with safe extrapolation across digit sizes."""
    digits = float(digits)
    seconds = max(1, int(seconds))
    threads = max(1, int(threads))
    if degree is None:
        if digits < 108.0:
            msieve_degree = 4
        elif digits < 220.0:
            msieve_degree = 5
        else:
            msieve_degree = 6
    elif int(degree) <= 3:
        msieve_degree = 4
    elif int(degree) in (4, 5, 6):
        msieve_degree = int(degree)
    else:
        msieve_degree = 6

    stage1_norm, stage2_norm = _interp_msieve_norms(digits, msieve_degree)

    # Relax stage 2 (and gently stage 1) on short budgets so root optimization
    # reliably produces multiple ranked candidates within the wall-clock limit.
    if seconds <= 60:
        stage1_norm *= 1.3
        stage2_norm *= 2.5
    elif seconds <= 120:
        stage2_norm *= 1.8

    # Relaxed min_evalue ensures Msieve flushes all root-optimized candidates to .p.
    min_evalue = 1e-30
    poly_deadline = max(2, int(seconds * threads * 0.35))

    nfs_args = (
        f'polydegree={msieve_degree} '
        f'stage1_norm={stage1_norm:.3e} '
        f'stage2_norm={stage2_norm:.3e} '
        f'min_evalue={min_evalue:.1e} '
        f'poly_deadline={poly_deadline}'
    )
    return {
        'digits': digits,
        'degree': msieve_degree,
        'stage1_norm': stage1_norm,
        'stage2_norm': stage2_norm,
        'min_evalue': min_evalue,
        'poly_deadline': poly_deadline,
        'nfs_args': nfs_args,
    }


def _derive_msieve_seeds(rng_seed):
    if rng_seed is None:
        return None
    seed_int = int(rng_seed)
    if seed_int == 0:
        return (1, 2)
    digest = hashlib.sha256(f'gnfs-msieve-poly:{seed_int}'.encode('ascii')).digest()
    s1 = int.from_bytes(digest[0:4], 'little') or 1
    s2 = int.from_bytes(digest[4:8], 'little') or 2
    return (s1, s2)


def _default_msieve_binary():
    try:
        from python.runfiles import runfiles
        rf = runfiles.Create()
        if rf is None:
            return None
        name = 'msieve/msieve' + ('.exe' if os.name == 'nt' else '')
        resolved = rf.Rlocation(name, source_repo='')
        if resolved and Path(resolved).is_file():
            return str(Path(resolved).resolve())
    except Exception:
        pass
    return None


def _check_selection_cache(work: Path, n: int, settings: dict, requested_backend: str):
    cache_path = work / 'selection.json'
    if not cache_path.exists():
        return None
    saved = json.loads(cache_path.read_text(encoding='utf-8'))
    if saved['n'] != str(n) or saved['settings'] != settings:
        raise ValueError('polynomial selection cache belongs to different N/settings')
    saved_backend = saved.get('polyselect_backend')
    if requested_backend != 'auto' and saved_backend and saved_backend != requested_backend:
        raise ValueError(
            f'polynomial selection cache belongs to backend {saved_backend!r}, '
            f'requested {requested_backend!r}'
        )
    candidate = work / saved['selected']
    if hashlib.sha256(candidate.read_bytes()).hexdigest() != saved['selected_sha256']:
        raise ValueError('saved polynomial selection was modified')
    return candidate


def select_msieve(n, work, settings, backend, msieve_binary, *,
                  threads=1, seconds=300, rng_seed=None):
    """Run native Msieve Kleinjung polynomial selection without Docker."""
    if not msieve_binary:
        raise ValueError('native Msieve polynomial selection requires msieve_binary')
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    cached = _check_selection_cache(work, n, settings, 'msieve')
    if cached is not None:
        return cached

    began = time.monotonic()
    digits = math.log10(n)
    req_degree = settings.get('degree')
    # Msieve's calibrated degree-5 Kleinjung table starts at 100 digits; below
    # 100 digits, planner.hpp's coarse nb<=500->5 default is outperformed by
    # Msieve's calibrated degree-4 table (80..125 digits).
    if digits < 100.0 and req_degree == 5:
        req_degree = None
    params = msieve_poly_params(digits, req_degree, seconds, threads)
    seeds = _derive_msieve_seeds(rng_seed)

    def _run_msieve_once(run_params, run_seconds):
        for stale in ('msieve.dat', 'msieve.dat.p', 'msieve.dat.m', 'msieve.dat.ms',
                      'msieve.fb', 'msieve.log'):
            (work / stale).unlink(missing_ok=True)

        command = [
            str(msieve_binary),
            '-np', run_params['nfs_args'],
            '-z',
            '-s', 'msieve.dat',
            '-nf', 'msieve.fb',
            '-l', 'msieve.log',
            '-t', str(max(1, int(threads))),
        ]
        if seeds is not None:
            command.extend(['-R', f'{seeds[0]:08x},{seeds[1]:08x}'])
        command.extend(['-v', str(n)])

        logfile = work / 'msieve-poly.log'
        log_message(
            f'polyselect (msieve): degree={run_params["degree"]}, budget={run_seconds}s, '
            f'deadline={run_params["poly_deadline"]}cpu-s, threads={threads}, log={logfile}'
        )

        timed_out_run = False
        rc_run = None
        rss_run = None
        with logfile.open('w', encoding='utf-8') as log:
            process = subprocess.Popen(command, cwd=work, stdout=log, stderr=subprocess.STDOUT)
            try:
                try:
                    rc_run = process.wait(timeout=max(1, int(run_seconds)))
                except subprocess.TimeoutExpired:
                    timed_out_run = True
                    log_message(f'polyselect (msieve): wall deadline {run_seconds}s reached; recovering flushed candidates')
                    process.terminate()
                    try:
                        rc_run = process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        rc_run = process.wait()
                rss_run = peak_rss(process)
            except BaseException:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                raise

        found = {}
        p_file = work / 'msieve.dat.p'
        if p_file.is_file():
            for poly in parse_msieve_candidates(p_file.read_text(encoding='utf-8', errors='replace'), n):
                found[render(poly)] = poly
        fb_file = work / 'msieve.fb'
        if fb_file.is_file():
            try:
                fb_poly = parse_msieve_fb(fb_file.read_text(encoding='utf-8', errors='replace'), n)
                key = render(fb_poly)
                if key not in found:
                    fb_poly.setdefault('msieve_norm', None)
                    fb_poly.setdefault('msieve_alpha', None)
                    fb_poly.setdefault('msieve_e', None)
                    fb_poly.setdefault('rroots', None)
                    found[key] = fb_poly
            except ValueError:
                pass
        return found, rc_run, timed_out_run, rss_run, logfile

    collected, rc, timed_out, proc_peak_rss, logfile = _run_msieve_once(params, seconds)
    if not collected and not timed_out:
        relaxed_s2 = max(params['stage2_norm'] * 50.0, params['stage1_norm'] * 2.0)
        retry_seconds = max(5, int(seconds // 2))
        retry_deadline = max(2, int(retry_seconds * max(1, int(threads)) * 0.35))
        retry_params = dict(
            params,
            stage2_norm=relaxed_s2,
            poly_deadline=retry_deadline,
            nfs_args=(
                f'polydegree={params["degree"]} '
                f'stage1_norm={params["stage1_norm"]:.3e} '
                f'stage2_norm={relaxed_s2:.3e} '
                f'min_evalue={params["min_evalue"]:.1e} '
                f'poly_deadline={retry_deadline}'
            ),
        )
        log_message(
            f'polyselect (msieve): 0 candidates on first pass; retrying with relaxed '
            f'stage2_norm={relaxed_s2:.3e}'
        )
        collected, rc, timed_out, retry_rss, logfile = _run_msieve_once(retry_params, retry_seconds)
        if retry_rss is not None:
            proc_peak_rss = max(proc_peak_rss or 0, retry_rss)
        params = retry_params

    log_text = logfile.read_text(encoding='utf-8', errors='replace') if logfile.exists() else ''
    ver_match = re.search(r'Msieve v\.\s*([^\r\n]+)', log_text)
    msieve_version = ver_match.group(1).strip() if ver_match else 'unknown'

    if not collected:
        raise RuntimeError(
            f'no valid Msieve polynomial candidate (exit={rc}, timed_out={timed_out}); '
            f'increase --poly-seconds (see {logfile})'
        )

    bf, bg, area = _common_e_params(settings)
    candidates_list = list(collected.values())
    # If Msieve flushed a large stream of candidates, keep the top 256 by
    # Msieve's internal score (plus any candidate without msieve_e) before
    # evaluating the common Murphy E score.
    if len(candidates_list) > 256:
        unscored = [p for p in candidates_list if p.get('msieve_e') is None]
        with_e = sorted(
            (p for p in candidates_list if p.get('msieve_e') is not None),
            key=lambda p: p['msieve_e'],
            reverse=True,
        )
        candidates_list = unscored + with_e[:max(1, 256 - len(unscored))]

    scored = []
    for poly in candidates_list:
        score = score_polynomial(poly, bf=bf, bg=bg, area=area)
        scored.append((score['murphy_E_common'], poly.get('msieve_e') or 0.0, poly, score))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)

    accepted = []
    max_accepted = 8
    for i, (_, _, poly, score) in enumerate(scored):
        path = work / f'candidate-{i}.poly'
        path.write_text(render(poly), encoding='utf-8')
        check = subprocess.run(
            [str(backend), str(n), '--poly-file', str(path), '--plan'],
            capture_output=True, text=True,
        )
        if check.returncode == 0:
            accepted.append({
                'file': path.name,
                'murphy_E': score['murphy_E_common'],
                'murphy_E_common': score['murphy_E_common'],
                'msieve_e': poly.get('msieve_e'),
                'alpha': score['alpha_alg'],
                'alpha_alg': score['alpha_alg'],
                'alpha_rat': score['alpha_rat'],
                'skew': score['skew'],
                'log_norm': score['log_norm'],
                'rroots': poly.get('rroots'),
                'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            })
            if len(accepted) >= max_accepted:
                break
        else:
            (work / f'candidate-{i}.check.log').write_text(check.stderr, encoding='utf-8')

    if not accepted:
        raise RuntimeError(f'no Msieve polynomial passed native irreducibility check; see {logfile}')

    selected = accepted[0]
    wall_seconds = time.monotonic() - began
    overall_peak_rss = proc_peak_rss if (isinstance(proc_peak_rss, int) and proc_peak_rss > 0) else peak_rss()
    disk_bytes = _measure_dir_bytes(work)
    metadata = {
        'polyselect_backend': 'msieve',
        'msieve_version': msieve_version,
        'rng_seed': rng_seed,
        'msieve_seeds': list(seeds) if seeds is not None else None,
        'msieve_params': params,
        'msieve_exit_code': rc,
        'timed_out': timed_out,
        'n': str(n),
        'settings': settings,
        'common_e_params': {'bf': bf, 'bg': bg, 'area': area, 'alpha_bound': 2000},
        'candidates': accepted,
        'selected': selected['file'],
        'selected_sha256': selected['sha256'],
        'seconds': wall_seconds,
        'wall_seconds': wall_seconds,
        'peak_rss_bytes': overall_peak_rss,
        'disk_bytes': disk_bytes,
        'cado_diff_notes': CADO_DIFF_NOTES,
    }
    atomic_json(work / 'selection.json', metadata)
    log_message(
        f'polyselect (msieve): selected murphy_E_common={selected["murphy_E_common"]:.6g} '
        f'(msieve_e={selected["msieve_e"]}, alpha={selected["alpha"]:.3f}), '
        f'{len(accepted)} valid candidates'
    )
    return work / selected['file']


# ---------------------------------------------------------------------------
# CADO Docker polyselect helpers & unified `select` entry point
# ---------------------------------------------------------------------------

def cado_command(image, work, *command):
    return ['docker', 'run', '--rm', '--name', 'gnfs-poly-' + uuid.uuid4().hex[:12],
            '--hostname', 'buildkitsandbox', '--mount', f'type=bind,source={work},target=/work',
            image, *map(str, command)]


def stage(image, work, binary, options, seconds, logfile):
    # CADO's -maxtime is not a reliable hard deadline for all builds. Enforce
    # an external deadline, and line-buffer completed candidates for recovery.
    command = cado_command(image, work, 'timeout', '--kill-after=5', seconds, 'stdbuf', '-oL', '-eL',
                           '/cado/build/buildkitsandbox/polyselect/' + binary, *options)
    container = command[command.index('--name') + 1] if '--name' in command else None
    log_message(f'polyselect: {binary}, budget={seconds}s, log={logfile}')
    stop_poll = threading.Event()
    sampled_peaks = []

    def _poll():
        if not container:
            return
        while not stop_poll.is_set():
            val = _sample_docker_container_memory(container)
            if val is not None and val > 0:
                sampled_peaks.append(val)
            stop_poll.wait(0.5)

    with logfile.open('w', encoding='utf-8') as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        poller = threading.Thread(target=_poll, daemon=True) if container else None
        if poller is not None:
            poller.start()
        try:
            rc = process.wait()
        except BaseException:
            if container:
                subprocess.run(['docker', 'stop', '-t', '5', container],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
            process.wait()
            raise
        finally:
            stop_poll.set()
            if poller is not None:
                poller.join(timeout=2.0)
        child_peak = peak_rss(process)
        peak = max(sampled_peaks) if sampled_peaks else child_peak
        _STAGE_PEAK_RSS_BYTES[str(logfile)] = peak
    if rc not in (0, 124, 137):
        raise RuntimeError(f'{binary} exited {rc}; see {logfile}')
    return rc


def parameters(n, image):
    image_id = subprocess.check_output(
        ['docker', 'image', 'inspect', '--format', '{{.Id}}', image], text=True).strip()
    script = r'''
import json,re,subprocess,sys
from pathlib import Path
digits=len(sys.argv[1])
files=[p for p in Path('/cado/parameters/factor').glob('params.c*') if re.fullmatch(r'params\.c\d+',p.name)]
path=min(files,key=lambda p:(abs(int(p.name[8:])-digits),int(p.name[8:])<digits))
values={}
for line in path.read_text().splitlines():
 line=line.split('#',1)[0]
 if '=' in line:
  key,value=map(str.strip,line.split('=',1)); values[key]=value
print(json.dumps(dict(file=str(path),values=values,revision=subprocess.check_output(['git','-C','/cado','rev-parse','HEAD'],text=True).strip())))
'''
    metadata = json.loads(subprocess.check_output(
        # CUDA images print a banner from their default entrypoint. This is a
        # machine-readable probe: run Python directly so stdout contains JSON.
        ['docker', 'run', '--rm', '--entrypoint', 'python3', image,
         '-c', script, str(n)], text=True))
    metadata['image_id'] = image_id
    return metadata


def select(n, work, settings, backend, image='cado-nfs-local', threads=1, seconds=300,
           seed=None, reuse_size_log=None, p_override=None, *,
           polyselect_backend='auto', msieve_binary=None, rng_seed=None):
    """Return the highest-scoring validated candidate under common E conditions.

    Every candidate is checked by the native irreducibility witness before use.
    Actual GPU throughput must still be benchmarked when replacing a saved pair.
    """
    if polyselect_backend not in ('auto', 'msieve', 'cado'):
        raise ValueError(f'unsupported polyselect_backend: {polyselect_backend!r}')
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    cached = _check_selection_cache(work, n, settings, polyselect_backend)
    if cached is not None:
        return cached

    if polyselect_backend == 'auto':
        if reuse_size_log is not None or p_override is not None or seed is not None:
            resolved_backend = 'cado'
        else:
            msieve_bin = msieve_binary or _default_msieve_binary()
            if msieve_bin is not None:
                resolved_backend = 'msieve'
                msieve_binary = msieve_bin
            else:
                resolved_backend = 'cado'
    else:
        resolved_backend = polyselect_backend

    if resolved_backend == 'msieve':
        if msieve_binary is None:
            raise ValueError('polyselect_backend="msieve" requires msieve_binary')
        return select_msieve(
            n, work, settings, backend, msieve_binary,
            threads=threads, seconds=seconds, rng_seed=rng_seed,
        )

    began = time.monotonic()
    metadata = parameters(n, image)
    values = metadata['values']

    def number(key, default):
        from decimal import Decimal
        return int(Decimal(values.get('tasks.polyselect.' + key, str(default))))

    size_log = work / 'size.log'
    _STAGE_PEAK_RSS_BYTES.pop(str(size_log), None)
    if reuse_size_log:
        size_log.write_bytes(Path(reuse_size_log).read_bytes())
        size_rc = None
        size_peak_rss = None
    else:
        size_rc = stage(image, work, 'polyselect', [
            '-n', n, '-degree', settings['degree'], '-P', p_override or number('P', 65000),
            '-admin', number('admin', 0), '-admax', number('admax', 38000),
            '-incr', number('incr', 210), '-nq', number('nq', 78125), '-t', threads],
            max(1, seconds * 2 // 5), size_log)
        size_peak_rss = _STAGE_PEAK_RSS_BYTES.pop(str(size_log), None)
    raw = parse_candidates(size_log.read_text(encoding='utf-8', errors='replace'), n)
    raw = sorted((p for p in raw if p['exp_E'] is not None), key=lambda p: p['exp_E'])[:8]
    inputs = []
    if seed:
        inputs += parse_candidates(Path(seed).read_text(encoding='utf-8'), n)
    inputs += raw
    if not inputs:
        raise RuntimeError(f'no valid size-optimized polynomial; increase --poly-seconds (see {size_log})')
    (work / 'root-input.poly').write_text('\n'.join(render(p) for p in inputs), encoding='utf-8')
    bf, bg, area = _common_e_params(settings)
    root_log = work / 'root.log'
    _STAGE_PEAK_RSS_BYTES.pop(str(root_log), None)
    root_rc = stage(image, work, 'polyselect_ropt', [
        '-inputpolys', '/work/root-input.poly', '-t', threads, '-ropteffort', 8,
        '-area', int(area), '-Bf', settings['lp'], '-Bg', settings['lp']],
        max(1, seconds * 3 // 5), root_log)
    root_peak_rss = _STAGE_PEAK_RSS_BYTES.pop(str(root_log), None)
    ranked = sorted((p for p in parse_candidates(root_log.read_text(encoding='utf-8', errors='replace'), n)
                     if p['murphy_E'] is not None and p['murphy_E'] > 0),
                    key=lambda p: p['murphy_E'], reverse=True)
    accepted = []
    for i, poly in enumerate(ranked):
        path = work / f'candidate-{i}.poly'
        path.write_text(render(poly), encoding='utf-8')
        check = subprocess.run([str(backend), str(n), '--poly-file', str(path), '--plan'],
                               capture_output=True, text=True)
        if check.returncode == 0:
            common = score_polynomial(poly, bf=bf, bg=bg, area=area)
            accepted.append(dict(
                file=path.name,
                murphy_E=poly['murphy_E'],
                murphy_E_common=common['murphy_E_common'],
                alpha_alg=common['alpha_alg'],
                alpha_rat=common['alpha_rat'],
                log_norm=common['log_norm'],
                skew=common['skew'],
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            ))
        else:
            (work / f'candidate-{i}.check.log').write_text(check.stderr, encoding='utf-8')
    if not accepted:
        raise RuntimeError(f'no root-optimized polynomial passed validation; see {root_log}')
    selected = accepted[0]
    stage_peaks = [v for v in (size_peak_rss, root_peak_rss) if isinstance(v, int) and v > 0]
    overall_peak_rss = max(stage_peaks) if stage_peaks else peak_rss()
    disk_bytes = _measure_dir_bytes(work)
    wall_seconds = time.monotonic() - began
    metadata.update(polyselect_backend='cado',
                    n=str(n), settings=settings, candidates=accepted,
                    common_e_params={'bf': bf, 'bg': bg, 'area': area, 'alpha_bound': 2000},
                    size_log_sha256=hashlib.sha256(size_log.read_bytes()).hexdigest(),
                    size_log_reused=bool(reuse_size_log),
                    seed_sha256=hashlib.sha256(Path(seed).read_bytes()).hexdigest() if seed else None,
                    selected=selected['file'], selected_sha256=selected['sha256'],
                    size_exit_code=size_rc, root_exit_code=root_rc,
                    seconds=wall_seconds,
                    wall_seconds=wall_seconds,
                    peak_rss_bytes=overall_peak_rss,
                    stage_peak_rss_bytes={'size': size_peak_rss, 'root': root_peak_rss},
                    disk_bytes=disk_bytes,
                    cado_diff_notes=CADO_DIFF_NOTES)
    atomic_json(work / 'selection.json', metadata)
    log_message(f'polyselect: selected MurphyE={selected["murphy_E"]:.6g}, {len(accepted)} valid candidates')
    return work / selected['file']
