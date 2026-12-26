# 実測駆動 GNFS パラメータ最適化プランナー（#30 / ARCH-07）

- 実装: `tools/param_planner.py`（Bazel ターゲット `//:param_planner`、`//:param_planner_unit`）、`tools/gnfs.py`（`--auto-plan` / `--param-plan`）
- 関連: #30, #39, #11, #42, #44, #33, #34, #35, #36, #23

## 設計概要

桁数ベースの静的テーブル（`src/planner.hpp`）をそのまま盲信するのではなく、**静的テーブルを必ず Trial 0（`static_baseline`）に固定したうえで**、多項式品質（`#39` `score_polynomial` の `murphy_E_common`, `alpha_alg`, `skew`, `log_norm`）と単一 GPU 資源予算（`#44` `docs/budgets/m1-m2-budget.json`）に基づき探索候補を生成・試験収集し、**全工程推定時間最小かつ資源制約適合・証明書 100% 合格**の計画を選択する。

### 探索軸と予算制御

1. **side 別 `B` / `lpb0` / `lpb1` / `mfb0` / `mfb1`**: 静的既定値から `B` スケーリング（0.75× / 1.35×）、非対称 `lpb0`/`lpb1`、および行列縮小を狙うタイト `lpb` を展開（Msieve `lpb < 48` およびネイティブ `mfb <= 128` 制約を厳守）。
2. **`q` 範囲と複数 q-band 評価**: 静的 `q_min` からの上方シフト（2× / 4×）と複数帯域サンプリングを行い、短期パイロットが低 `q_min` の局所収率に騙されて累積重複爆発を踏まないよう、`B / q_min` に基づく累積 cross-q 重複モデル（c130 `arch-through3` 実測 `B/q_min=240 -> 47.8%` で校正）を組み込んでいる。
3. **タイル幾何（`width × height`）**: 単一 GPU VRAM に余裕がある場合は `2w × 2h` / `2w × h` / 高 skew 向け横長幾何を優先し、VRAM 予算がタイトな場合（既定値推定が予算の 75% 超）は自動的に縮小幾何（`w/2 × h/2`, `w/2 × h`）を最優先する。
4. **コファクタ / ECM 予算**: `tools/tune.py` の `fast` / `balanced` / `deep` プリセットを実測評価。
5. **単一 GPU 資源制約とヒステリシス**: VRAM・ホスト RAM・ディスク・Msieve `MAX_RELATIONS` / `lpb < 48` の全制約チェックと独立証明書検証（`certificates_invalid == 0`）を必須とし、静的既定値を 2% 以上上回る場合のみ切り替える。
6. **再現性と完了状態の厳密分離**: `plan.json` と `plan.md` に `seed`・`poly_sha256`・全候補実測・コストモデル校正定数・選択 CLI フラグを保存し、パイロット推定は常に `completion_status = "pilot_only_estimated"` としてフル完走実績と明確に分離する。

### 全工程コストモデル校正定数（`#42` / `#44` c130 実測由来）

- LA スループット: `3.045e9` bit-ops/s @ 16T（c130 同一行列 `940,735 × 940,914`, nnz `107.36M`, Msieve 中央値 `518.3 s` より算出、スレッド数でスケーリング）
- Filter 時間 / Peak RSS: `12.69 us / unique_rel` @ 16T、`36.1 B / unique_rel`
- Import + Dedup: `43.24 us / raw_rel`
- Sqrt: `174.56 us / matrix_row`

## 未知入力ホールドアウト評価（2026-12-26 JST、RTX 4090 / 20T）

校正に使っていない新規生成の 2 入力（`validation/issue30/holdout_eval.json`）で、Msieve ネイティブ多項式（`#39`）と静的既定テーブルを比較した。

### 1. 未知 c90（298-bit — **フル E2E 完走検証済み `full_e2e_verified`**）

- プランナー実行（80 タイル × 10 候補、`--filter`、seed=30、`M1_single_gpu_e2e_24gib`）: **22.67 s**
- 選択計画: `geometry_4096x2048`（静的 `2048×1024` → `4096×2048`、VRAM 推定 178 MiB ≪ 20 GiB、予測 1.692× 高速化）

| 指標 | 静的既定テーブル (`2048×1024`) | プランナー選択計画 (`4096×2048`) | 変化 |
|---|---:|---:|---:|
| **フル E2E Wall（`prod == N` 検証済み）** | **169.58 s** | **112.39 s**（プランナー 22.7 s 込みでも **135.1 s**） | **−33.7%（1.509× 高速）** / 込み −20.4% |
| 収集時間（GPU） | 88.41 s | **40.88 s** | **−53.8%（2.16× 高速）** |
| 関係式（raw → distinct / 重複率） | 1,903,675 → 1,464,374（23.1%） | 1,902,688 → **1,550,719（18.5%）** | 重複率 **−4.6 pp** |
| Filter 後行列（rows × cols / nnz） | `61,543 × 61,770` / `5,888,340` | **`52,308 × 52,535` / `4,989,862`** | **−15.0% 行 / −15.3% nnz** |
| LA / Sqrt 時間 | 10.39 s / 5.85 s | **7.92 s / 2.42 s** | **−23.7% / −58.7%** |
| Peak Host RSS | 537.2 MB | 576.4 MB（24 GiB 予算内 PASS） | PASS |

### 2. 未知 c130（431-bit — **段階実測・未完走 `stage_measured_partial_not_full_e2e`**）

- プランナー実行（64 タイル × 10 候補、seed=30、`M1_single_gpu_e2e_24gib`）: **55.61 s**
- 静的既定値（`lpb=28/28, 8192×4096`）: パイロット `25,893 unique/s`、推定 E2E `3,617.7 s`、推定ディスク `9.78 GB`。
- 同一 `lpb` 最高収率候補: `geometry_16384x8192`（`27,525 unique/s`、**+6.3%**、推定 VRAM `1,641 MiB`、推定 E2E `3,535.4 s`）。
- 全工程コスト最小選択候補: `lim_lpb_mfb_tight_lpb_27_27`（`lpb0=27, lpb1=27, mfb=54`）。`unique/s` 自体は `25,893 → 14,609 /s`（独立ホールドアウト 600 タイルでも `q=25k`: `49,600 → 28,125 /s`, `q=500k`: `22,203 → 12,216 /s`、証明書 2000/2000 合格）へ低下するが、必要ユニーク件数と行列規模が約半減するため dedup・filter・LA（二次規模）・ディスク（`9.78 GB → 5.07 GB`）が大きく縮み、全工程推定 E2E は **`2,340.8 s`（−35.3% 予測）**。**※ c130 については未完走の段階実測＋コストモデル推定であり、フル完走実績とは厳密に区別する。**

## 使い方

```powershell
# スタンドアロンで計画生成（plan.json / plan.md 出力）
bazel run //:param_planner -- --binary bazel-bin/gnfs_native.exe --n <N> --poly-file <poly> --msieve-binary bazel-bin/external/+_repo_rules+msieve/msieve.exe --work-dir out/plan --pilot-tiles 64 --max-trials 10 --seed 30 --filter

# 生成済み計画を検証適用して E2E 実行（N と poly SHA-256 を自動照合）
bazel run //:gnfs -- <N> --poly-file <poly> --param-plan out/plan/plan.json

# 多項式選択〜パイロット計画〜E2E 実行を 1 コマンドで自動化
bazel run //:gnfs -- <N> --auto-plan --plan-pilot-tiles 64 --plan-seed 30
```
