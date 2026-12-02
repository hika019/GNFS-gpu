"""Exact two-sided permutation test on the difference of medians of two samples of wall seconds.
Usage: py -I significance.py AB_SUMMARY_JSON REGION METRIC A B  (runs from summarize_ab.py output)"""
import itertools, json, statistics, sys
data = json.load(open(sys.argv[1]))['runs']
region, metric, a, b = sys.argv[2:6]
xa = [r[metric] for r in data if r['region'] == region and r['binary'] == a]
xb = [r[metric] for r in data if r['region'] == region and r['binary'] == b]
obs = statistics.median(xb) - statistics.median(xa)
allv = xa + xb; n = len(xa); count = total = 0
for idx in itertools.combinations(range(len(allv)), n):
    ga = [allv[i] for i in idx]; gb = [allv[i] for i in range(len(allv)) if i not in idx]
    d = statistics.median(gb) - statistics.median(ga); total += 1
    if abs(d) >= abs(obs) - 1e-12: count += 1
sep = max(xb) < min(xa) or max(xa) < min(xb)
print(json.dumps({'region': region, 'metric': metric, 'a': a, 'b': b, 'n_a': len(xa), 'n_b': len(xb),
  'median_a': statistics.median(xa), 'median_b': statistics.median(xb), 'min_max_a': [min(xa), max(xa)], 'min_max_b': [min(xb), max(xb)],
  'median_diff_b_minus_a': round(obs, 4), 'ratio_b_over_a': round(statistics.median(xb) / statistics.median(xa), 4),
  'permutation_p_two_sided': round(count / total, 5), 'ranges_disjoint': sep}))
