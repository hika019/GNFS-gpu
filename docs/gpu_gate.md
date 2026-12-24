# GPU 差分検証ゲート運用ガイド

本ドキュメントは、GNFS-gpu における GPU 差分検証ゲート（Issue #45）の運用ルール、検証対象 6 ゲート、ローカル実行手順（Windows / Linux）、セルフホスト GPU ランナーの信頼境界、および PR への記録方法を定義します。

## 基本方針

1. **未実行（`NOT_RUN`）・スキップ（`SKIPPED`）は絶対に PASS 扱いにしない**
   - `tools/gpu_gate.py --validate-report` は、必須 6 ゲートすべてが `PASS` であり、かつ実行プロベナンス（40 桁 `git_commit`、OS、GPU モデル、NVIDIA ドライバ、CUDA 13+、`gnfs_native` / `gnfs_cpu` の SHA-256）が欠損なく紐づいている場合のみ終了コード `0` を返します。
   - `--gates` で部分実行した場合は、未実行のゲートが自動的に `NOT_RUN` として記録され、総合判定は必ず `FAIL`（終了コード `1`）になります。
2. **小入力の全点リファレンスと運用プロファイルの両方を検証する**
   - 小入力での `--audit --exact-audit`（CPU 全点厳密参照との完全一致）だけでなく、運用タイル形状（`4096x2048`、fused シーブ有効）での `bounded` / `throughput` / `unfused` 差分と `GNFS_SIEVE_BITMAP_AUDIT=1` を毎回確認します。
3. **セルフホスト GPU ランナーの信頼境界**
   - `.github/workflows/gpu-gate.yml` は `workflow_dispatch`（手動トリガー）のみを許可し、`pull_request` / `pull_request_target` による未信頼フォーク PR の自動実行を禁止しています。
   - セルフホスト GPU ランナーが未接続の環境では、メンテナまたは開発者が単一 GPU（Windows / Linux、CUDA 13+）で手動ゲートを実行し、生成された `gpu_gate_summary.md` を PR に記録します。

## 必須 6 ゲート一覧

すべてのゲートは固定の決定的入力・多項式（`.poly`）を使用し、実行ごとのログを `out/gpu-gate/logs/` に保存します。

| Gate | 検証内容 | 主な合格条件 |
| :--- | :--- | :--- |
| `exact_audit` | 小入力全点リファレンス（60-bit 半素数、`256x128` × 2 タイル、`gnfs_native --audit --exact-audit` vs `gnfs_cpu`） | `backend_only == 0`、`missed_by_sieve == 0`、`missed_by_cofactor == 0`、`recall == 1.0`、CPU 出力と正規化リレーション集合・SHA-256 が完全一致 |
| `operational_profile` | 運用形状（37 桁 4 次多項式、`4096x2048` × 2 タイル、fused 有効）で `bounded` / `throughput` / `unfused` (`GNFS_FUSED_SIEVE=0`) を比較 | `bounded` / `throughput` の両方で `GNFS_SIEVE_BITMAP_AUDIT=1` が全ワード（262,144 words / 8,388,608 points）一致し、3 実行の検証済みリレーション SHA-256 が完全一致 |
| `dedup_order` | ストリーム並列度・完了順不変性（`--gpu-inflight` 1 / 2 / 6、6 タイル） | `dedup=exact` かつ 3 条件で raw 件数・`(a,b)` 重複排除後件数・multiset / dedup / タイル別 SHA-256 が完全一致 |
| `oom_budget` | VRAM メモリ予算強制（非モニック 3 次、`1024x64` × 2 タイル、無制限 vs `--gpu-memory-budget-mib 1`） | 予算 1 MiB 実行で `reserved_peak <= 1048576`、`budget_retries > 0`、プール会計不変条件成立、無制限実行とリレーション完全一致 |
| `resume` | 中断・再開整合性（2 タイル収集 → 破損 `tile-2.rels.tmp` を配置 → 4 タイルへ再開 vs 連続 4 タイル） | 既存コミット済み `tile-0.rels` / `tile-1.rels` のバイト列・SHA-256・`mtime` が不変、`tile-2.rels.tmp` が解消され、最終 4 タイルが連続実行と完全一致 |
| `la_kernel` | GPU 収集 + ネイティブ LA カーネル（`filter.hpp`）+ 代数的平方根（`square_root`）の E2E | `filter:` が `dependencies >= 1` を出力し、`factor p q` が `1 < p < N`, `1 < q < N`, `p * q == N` を独立検証で満たす |

## ローカル実行手順（Windows / Linux、単一 GPU・CUDA 13+）

### 1. 推奨：レポート生成付き実行（PR 提出用）

リポジトリルートで以下を実行します（Windows PowerShell / Linux bash 共通）：

```bash
bazel run //:gpu_gate -- --output-dir out/gpu-gate
```

実行後、以下の成果物が `out/gpu-gate/` に出力されます。

- `out/gpu-gate/gpu_gate_report.json`: プロベナンス（`git_commit`, `git_dirty`, OS, GPU, ドライバ, CUDA バージョン, バイナリ SHA-256）と 6 ゲートの結果・メトリクス
- `out/gpu-gate/gpu_gate_summary.md`: PR 本文へそのまま貼り付け可能な Markdown 要約表
- `out/gpu-gate/logs/*.log`: 各ゲート・各サブステップのコマンド・終了コード・標準出力・標準エラー全文
- `out/gpu-gate/nvrtc-cache/`: 6 ゲート間で共有する NVRTC コンパイルキャッシュ

### 2. レポートの厳格検証

生成したレポートが PR 受入基準を満たしているか検証します：

```bash
# Linux
python3 tools/gpu_gate.py --validate-report out/gpu-gate/gpu_gate_report.json

# Windows (PowerShell)
python tools/gpu_gate.py --validate-report out/gpu-gate/gpu_gate_report.json
```

すべての必須ゲートが `PASS` かつプロベナンスが完全であれば `VALID GPU GATE REPORT` を出力して終了コード `0` を返します。1 つでも `NOT_RUN` / `SKIPPED` / `FAIL` があるか、CUDA < 13 やプロベナンス欠損がある場合は終了コード `1` で失敗します。

### 3. Bazel テストターゲットとして実行

```bash
bazel test //:gpu_diff_gate --test_output=all
```

> **補足**: `bazel test` のサンドボックス内では `.git` が不可視なため、`//:gpu_diff_gate` はテスト実行時のみ `--allow-sandbox-git-missing` を付与します（`--test_env=GITHUB_SHA` を渡せば SHA も記録されます）。PR に添付する公式レポートは必ず `bazel run //:gpu_gate -- --output-dir out/gpu-gate` で生成し、`--validate-report` を通してください。

### 4. CPU のみのユニットテスト（CI 常時実行）

GPU 非搭載環境でも、ゲートランナーのバリデータ・ログパーサ・正規化ダイジェスト・部分実行時の `NOT_RUN` 拒否ロジックは CPU CI（`.github/workflows/cpu.yml`）の `//:gpu_gate_unit` で毎 PR 検証されます：

```bash
bazel test //:gpu_gate_unit --test_output=all
```

## セルフホスト GPU ランナーでの実行

ラベル `[self-hosted, gpu]` を持つ隔離ランナーが利用可能な場合は、GitHub Actions の **GPU differential gate** ワークフロー（`.github/workflows/gpu-gate.yml`）を信頼できるブランチ／コミット SHA 指定で `workflow_dispatch` 起動します。完了後、Step Summary に `gpu_gate_summary.md` が表示され、`out/gpu-gate/` 一式がアーティファクトとして保存されます。

## PR への記録ルール

GPU カーネル、シーブ、コファクタ化、GPU メモリプール、ディスパッチポリシー、シャード出力、または LA / 平方根に影響する PR では、`.github/pull_request_template.md` に従い以下を記載してください：

1. CPU CI（`//:gpu_gate_unit` および `//:nvrtc_smoke` を含む）がグリーンであること。
2. 対象コミット SHA に対して `out/gpu-gate/gpu_gate_summary.md` の全文（プロベナンス + 6 ゲート表 + `Overall Verdict: PASS`）を貼り付けること。
3. ゲート実行後にコードを追加修正した場合は、最終コミット SHA で再実行してレポートを更新すること（`git_dirty` のないクリーンな状態で最終ゲートを通すこと）。
