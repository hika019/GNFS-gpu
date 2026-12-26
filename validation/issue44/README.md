# Issue #44 (ARCH-20) 統合ベースライン・計測証跡（2026-12-26 JST）

RTX 4090 / Windows 11 WDDM / CUDA 13.4 / 16T CPU 環境で、現行 `HEAD`（PR #95 後＋本 PR の計測・後処理整備）に対して取得した非重複 12 工程ベースライン、計測オーバヘッド、WDDM プロセス VRAM、チェックポイント再開オーバヘッド、および M1 予算・ゲート判定の保存ディレクトリです。

## 保存ファイル

| ファイル | 内容 |
|---|---|
| `e2e_baseline.json` / `e2e_baseline.csv` | `tools/e2e_report.py` による非重複 E2E 工程内訳・リソース一覧・#25/#34/#36/#37 ゲート・M1 予算判定（8/8 PASS） |
| `c130_e2e_filtering.json` | c130（38.7M raw / 20.2M unique）の工程別時間・RSS・ディスク集計 |
| `s3_timing_study_summary.json` | S3-8K 220 タイル cold/warm × off/on（`n=3`, `sample_every=16`）の 3 回中央値・ばらつき・証明書一致 |
| `s3_1760_overhead.json` | S3-8K 1,760 タイル定常 warm off/on（`n=3`, `sample_every=16`）オーバヘッド（`process +2.60%`, `native +1.87%`） |
| `s3_vram_auto_summary.json` | S3-8K 1,760 タイル `auto`（`n=3`, `--sample-process-vram`）での WDDM PDH プロセス VRAM（809.7 MB）と FB/収集 RSS 分離 |
| `checkpoint_overhead.json` | 収集 440 タイル（220+220）および c130 実 LA（`dim=200,059` → `-ncr`、+0.33%）の再開オーバヘッド |

## 再現コマンド

```powershell
# 1) S3-8K timing_study (cold/warm x off/on, n=3)
bazel run //:timing_study -- --out out/my-44/study --runs 3 --sample-every 16 -- <gnfs_native> <N129> --poly-file polys/rsa129.poly --B 6000000 --lp 268435456 --k 2 --width 8192 --height 4096 --q-min 1000000 --q-max 1003000 --tiles 220 --gpu-dispatch-profile throughput --sieve-only --relation-dir '{rels}'

# 2) WDDM process VRAM + per-stage RSS (S3-8K 1760 tiles, warm, auto, n=3)
bazel run //:bench -- --out out/my-44/vram --runs 3 --cache-state warm --kernel-timing off --sample-process-vram -- <gnfs_native> <N129> --poly-file polys/rsa129.poly --B 6000000 --lp 268435456 --k 2 --width 8192 --height 4096 --q-min 1000000 --q-max 1050000 --tiles 1760 --gpu-dispatch-profile auto --sieve-only --relation-dir '{rels}'

# 3) c130 full Msieve vs CADO vs Cognition comparison (n=3 same-matrix LA)
bazel run //:postprocess_compare -- --relation-dir out/arch-through3-c130/rels --poly-file validation/arch-through3/c130.poly --output-dir out/my-c130 --msieve-binary <msieve.exe> --threads 16 --la-runs 3 --cado-timeout 3600 --same-matrix-timeout 3600 --cognition-image cado-nfs-cognition:latest

# 4) Unified non-overlapping E2E report & gate evaluation
bazel run //:e2e_report -- --budget docs/budgets/m1-m2-budget.json --profile M1_single_gpu_e2e_24gib --polyselect validation/arch-through3/polyselect.json --timing-study <study.json> --bench <vram/bench.json> --filtering validation/issue44/c130_e2e_filtering.json --comparison validation/arch-through3/c130-comparison-full.json --checkpoint-overhead validation/issue44/checkpoint_overhead.json --gpu-idle-pct 1.13 --out-json validation/issue44/e2e_baseline.json --out-csv validation/issue44/e2e_baseline.csv
```
