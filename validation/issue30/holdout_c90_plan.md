# GNFS-gpu Empirical Parameter Optimization Plan

> **Completion Status Disclaimer**: Pilot trials evaluate bounded tile regions (`completion_status = pilot_only_estimated`). Estimated E2E times are cost-model projections and MUST NOT be conflated with completed full factorization.

- **N**: `90d` (`298` bits)
- **Holdout label**: `holdout-c90`
- **Seed**: `30`
- **Budget profile**: `M1_single_gpu_e2e_24gib`
- **Polynomial**: `C:\Users\hikar\.gemini\antigravity\brain\d7bc6c16-6ff5-48ca-aead-a03f8137d1be\scratch\eval_39_30\c90_poly\msieve\candidate-0.poly` (`sha256=19c4d1b639bbdc68...`)
- **Polynomial quality**: `alpha_alg=-5.271`, `skew=6.09e+05`, `murphy_E_common=4.0467e-06`
- **Selected trial**: `geometry_4096x2048` (`lowest_estimated_e2e_cost_within_budget`)
- **Baseline vs Selected**: est. speedup `1.692x`, delta E2E `-85.0s`, delta unique/s `+6938.73`, delta dup `-0.02%`

## Candidate Comparison

| Trial | Axis | Key Params | Uniq/s | Dup % | Certs (ok/bad) | Filter (excess / RxC / nnz) | Est E2E (s) | VRAM / RAM / Disk | Budget | Status |
|---|---|---|---:|---:|---|---|---:|---|---|---|
| `static_baseline` | baseline | B=400000 lp=8388608 2048x1024 q=200000 | 5743.97 | 0.1% | 3029/0 | 140 / - | 207.8 | 106M / 22M / 0.32G | PASS | `pilot_only_estimated` |
| `lim_lpb_mfb_B_075x` | lim_lpb_mfb | B=300000 lp=8388608 2048x1024 q=200000 | 5347.19 | 0.1% | 2719/0 | 139 / - | 216.4 | 106M / 22M / 0.32G | PASS | `pilot_only_estimated` |
| `q_range_qmin_2x` | q_range | B=400000 lp=8388608 2048x1024 q=400000 | 5176.11 | 0.0% | 2591/0 | 135 / - | 218.4 | 106M / 22M / 0.32G | PASS | `pilot_only_estimated` |
| `geometry_4096x2048` * | geometry | B=400000 lp=8388608 4096x2048 q=200000 | 12682.70 | 0.1% | 6749/0 | 143 / - | 122.8 | 178M / 22M / 0.32G | PASS | `pilot_only_estimated` |
| `cofactor_fast` | cofactor | B=400000 lp=8388608 2048x1024 q=200000 | 6012.71 | 0.1% | 3029/0 | 140 / - | 200.8 | 106M / 22M / 0.32G | PASS | `pilot_only_estimated` |
| `geometry_2048x2048` | geometry | B=400000 lp=8388608 2048x2048 q=200000 | 8389.09 | 0.1% | 4161/0 | 143 / - | 158.8 | 130M / 22M / 0.32G | PASS | `pilot_only_estimated` |
| `geometry_1024x512` | geometry | B=400000 lp=8388608 1024x512 q=200000 | 2590.21 | 0.2% | 1312/0 | 120 / - | 396.5 | 88M / 22M / 0.32G | PASS | `pilot_only_estimated` |
| `lim_lpb_mfb_tight_lpb_22_22` | lim_lpb_mfb | B=400000 lpb=22/22 2048x1024 q=200000 | 2870.27 | 0.1% | 1450/0 | 126 / - | 189.9 | 106M / 22M / 0.17G | PASS | `pilot_only_estimated` |
| `cofactor_deep` | cofactor | B=400000 lp=8388608 2048x1024 q=200000 | 6105.19 | 0.1% | 3029/0 | 140 / - | 198.6 | 122M / 22M / 0.32G | PASS | `pilot_only_estimated` |
| `geometry_4096x512` | geometry | B=400000 lp=8388608 4096x512 q=200000 | 5972.53 | 0.1% | 3031/0 | 140 / - | 201.8 | 106M / 22M / 0.32G | PASS | `pilot_only_estimated` |

## Selected CLI Flags

```text
--B 400000 --lp 8388608 --lpb0 0 --lpb1 0 --mfb0 128 --mfb1 128 --k 2 --width 4096 --height 2048 --q-min 200000 --q-max 8388608 --curves 4 --ecm-b1 100 --ecm-b2 0 --rho 23170
```
