# GNFS-gpu Empirical Parameter Optimization Plan

> **Completion Status Disclaimer**: Pilot trials evaluate bounded tile regions (`completion_status = pilot_only_estimated`). Estimated E2E times are cost-model projections and MUST NOT be conflated with completed full factorization.

- **N**: `130d` (`431` bits)
- **Holdout label**: `holdout-c130`
- **Seed**: `30`
- **Budget profile**: `M1_single_gpu_e2e_24gib`
- **Polynomial**: `C:\Users\hikar\.gemini\antigravity\brain\d7bc6c16-6ff5-48ca-aead-a03f8137d1be\scratch\eval_39_30\c130_poly\msieve\candidate-0.poly` (`sha256=048953211dd76ad5...`)
- **Polynomial quality**: `alpha_alg=-6.030`, `skew=5.48e+04`, `murphy_E_common=3.4138e-06`
- **Selected trial**: `lim_lpb_mfb_tight_lpb_27_27` (`lowest_estimated_e2e_cost_within_budget`)
- **Baseline vs Selected**: est. speedup `1.546x`, delta E2E `-1276.9s`, delta unique/s `-11283.87`, delta dup `-0.01%`

## Candidate Comparison

| Trial | Axis | Key Params | Uniq/s | Dup % | Certs (ok/bad) | Filter (excess / RxC / nnz) | Est E2E (s) | VRAM / RAM / Disk | Budget | Status |
|---|---|---|---:|---:|---|---|---:|---|---|---|
| `static_baseline` | baseline | B=6000000 lp=268435456 8192x4096 q=25000 | 25893.00 | 0.2% | 10000/0 | - | 3617.7 | 489M / 672M / 9.78G | PASS | `pilot_only_estimated` |
| `lim_lpb_mfb_B_075x` | lim_lpb_mfb | B=4500000 lp=268435456 8192x4096 q=25000 | 24529.48 | 0.2% | 10000/0 | - | 3594.6 | 483M / 672M / 9.66G | PASS | `pilot_only_estimated` |
| `q_range_qmin_2x` | q_range | B=6000000 lp=268435456 8192x4096 q=50000 | 21528.99 | 0.1% | 10000/0 | - | 3655.3 | 489M / 672M / 9.50G | PASS | `pilot_only_estimated` |
| `geometry_16384x8192` | geometry | B=6000000 lp=268435456 16384x8192 q=25000 | 27524.85 | 0.3% | 10000/0 | - | 3535.4 | 1641M / 672M / 9.78G | PASS | `pilot_only_estimated` |
| `cofactor_fast` | cofactor | B=6000000 lp=268435456 8192x4096 q=25000 | 25324.52 | 0.2% | 10000/0 | - | 3648.7 | 489M / 672M / 9.78G | PASS | `pilot_only_estimated` |
| `geometry_8192x8192` | geometry | B=6000000 lp=268435456 8192x8192 q=25000 | 27457.25 | 0.2% | 10000/0 | - | 3539.3 | 873M / 672M / 9.78G | PASS | `pilot_only_estimated` |
| `geometry_4096x2048` | geometry | B=6000000 lp=268435456 4096x2048 q=25000 | 14389.24 | 0.2% | 7575/0 | - | 4720.4 | 201M / 672M / 9.78G | PASS | `pilot_only_estimated` |
| `lim_lpb_mfb_tight_lpb_27_27` * | lim_lpb_mfb | B=6000000 lpb=27/27 8192x4096 q=25000 | 14609.13 | 0.2% | 9011/0 | - | 2340.8 | 489M / 672M / 5.07G | PASS | `pilot_only_estimated` |
| `cofactor_deep` | cofactor | B=6000000 lp=268435456 8192x4096 q=25000 | 25375.93 | 0.2% | 10000/0 | - | 3645.8 | 505M / 672M / 9.78G | PASS | `pilot_only_estimated` |
| `geometry_16384x2048` | geometry | B=6000000 lp=268435456 16384x2048 q=25000 | 24860.27 | 0.3% | 10000/0 | - | 3674.3 | 489M / 672M / 9.78G | PASS | `pilot_only_estimated` |

## Selected CLI Flags

```text
--B 6000000 --lp 134217728 --lpb0 27 --lpb1 27 --mfb0 54 --mfb1 54 --k 2 --width 8192 --height 4096 --q-min 25000 --q-max 134217728 --curves 4 --ecm-b1 100 --ecm-b2 0 --rho 92682
```
