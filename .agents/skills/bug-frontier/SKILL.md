---
name: bug-frontier
description: >-
  GNFS-gpu におけるバグ調査・修正・性能退化調査を開始する前に必ず読む。
  入力から段ごとに事実を積み上げる検証フロンティア手法、結果 6 状態の区別、
  および Bazel / GPU 監査 / 証明書照合を含む修正完了条件を定義する。
---

# 検証フロンティア — GNFS-gpu バグ・性能調査の基本手法

全バグ対応・性能退化調査の基本。対象を入力→出力の処理段に分解し、各段の正当性と実測値を入力から順に「事実」として確定する。前段が proven でなければ下流の正誤は判定不能（発生場所≠真因）。proven 判定は実測のみで行い、推論やコード読解だけで proven にしない。

- **処理段（GNFS-gpu パイプライン）**:
  `入力・多項式選定 (polyselect)` → `Factor Base・格子変換 (factorbase / entries)` → `ふるい・マーキング (fused / unfused sieve, bitmap rank)` → `再ふるい・残余圧縮 (resieve, wide_strip_csr, wide_filter, wide_output)` → `補因子分解 (cof_quick, cof_coop, cof_wide_split, CPU fallback)` → `証明書転送・ホスト検証・シャード永続化 (cof_compact, verify, ShardWriter)` → `取込・厳密重複除去 (prepare, ExactRelationStore / msieve.sqlite3, job.dat)` → `後段 (Msieve -nc1 filter / -nc2 LA / -nc3 sqrt, または参照 CADO-NFS)` → `因数積の独立照合 (factors.json)`。
  VRAM プール（`MemoryPool`）と WDDM dispatch 制御（`bounded` / `throughput`）は収集段を横断する土台として扱う。
- **フロンティア** = proven 済の最下流の「次の段」。検証も修正も常にフロンティア段に対して行う。上流が未 proven のときは、下流症状（例：フィルタ不足・LA 失敗・GPU 低使用率）の調査より先に上流を proven にする。
- 各段で **correctness**（誤関係式・候補欠落・偽棄却・座標/残余/素因子破損・重複漏れ・再開不整合・TDR/OOM 異常）と **非 correctness**（GPU 空き・同期過多・ホスト検証/I/O 律速・重複除去遅延・空振りフィルタ・hang/stall）の両方を洗う。複数バグ前提。

## proven の具体手段（実測）

- **入力・多項式段**: `--settings` / `--plan` と `manifest.txt` / `job.poly`（共通根・原始性・inert prime witness）を機械突合する。
- **ふるい・再ふるい・補因子段**: `--audit` / `--exact-audit`（CPU 独立参照との全点照合）、`GNFS_SIEVE_BITMAP_AUDIT=1`（fused/unfused ビットマップ全点一致）、同一タイル領域・同一 seed での関係式集合（正規化 `(a, b)` multiset・SHA-256）一致、および `proofs/verify.py`（Lean 4、`sorryAx` ゼロ）で確定する。
- **検証・永続化・重複除去段**: 破損証明書・途中中断・再開の回帰テスト（`//:unit`, `//:finish_unit`, `//:advanced_cpu`）、`b >= 2^63` を含む 64-bit `(a, b)` 全ビット一致、`msieve_duplicates == 0` を確認する。
- **後段・最終出力段**: 出力因数が非自明（`1 < f < N`）かつ積が入力 $N$ と厳密一致することを独立再計算で検証する。

## ループ（1 iteration）

1. **観測を再現**: 固定入力・固定多項式・固定パラメータ（`//:bench`、`gnfs --sieve-only`、または RSA-110 等の固定領域）で再現し、工程別時間と関係式件数を採取する。
2. **異常を分類**: 【段】×【correctness / 非 correctness】で分類する（`time` / `verify_cache` / `gpu_memory` / `kernel_time` / `filtering.json` の実測値から）。
3. **フロンティア段を厳密検証**: proven か全バグかを確定する（subagent や `git worktree` を活用し、作業用 worktree は `git worktree remove` で後片付けする。`GNFS_KERNEL_TIMING=1` / `GNFS_PROFILE=1` / `GNFS_SIEVE_BITMAP_AUDIT=1` 等の env-gated 診断を使用可、一時トレースコードは報告後 revert）。
4. **全バグを真因修正**: 症状隠し・根拠のない cap・当該段の無効化・予算都合での有効補因子 reject・幾何学的 dedup の既定復活による見かけの高速化は修正ではない。真因が未特定なら修正せず調査を続ける。
5. **フルスイートを実走**: lead が Bazel テストを実走して確認する。
   - CPU / NVRTC 基本セット: `bazel test //:unit //:wide_unit //:cpu_e2e //:scale_cpu //:advanced_unit //:advanced_cpu //:finish_unit //:polyselect_unit //:progress_e2e //:bench_unit //:msieve_smoke //:msieve_e2e //:postprocess_compare_unit //:kernel_timing_unit //:timing_study_unit //:wddm_unit //:nvrtc_smoke`
   - GPU 変更時: `//:gpu_e2e`, `//:fused_gpu`, `//:gpu128_unit`, `//:advanced_gpu`, `//:memory_gpu`, `//:dispatch_gpu` 等の対象テストを追加実走。
   - 形式証明変更時: `python proofs/verify.py` を実走。
6. **フロンティア前進**: フロンティア段の proven を再確認 → フロンティア前進 → 再観測。
- **停止条件**: 全段 proven / 要ユーザ判断 / 割込。
- subagent の報告は推論として扱う。lead がテスト実走・grep・実測値で fact 化してから確定する。

# 結果の状態区別（6 状態、混同禁止）

最終終了コードや 1 行サマリだけで判断せず、各段のログ・証明書・件数推移を実測して判定する。

- **① regression**（修正前 PASS が修正ロジックで FAIL）と **② 既存バグ表面化**（修正が相殺・マスキング条件を外しただけ）は別物。顕在化箇所は修正位置と無関係でありうる。「修正後に出た = ①」と決めず、`git bisect` とマスキング関係で峻別する。
- **③ 関係式が出た／フィルタ通過した** ≠ **④ 証明書・因数積が独立検証で一致した**（欠落や unsound 検証を含む高速化を成功扱いしない）。
- **⑤ 時間・予算上限到達（正常な途中停止・追加収集要求）** ≠ **⑥ 収束しない・ハング・進行不能**。⑤ = 関係式・excess が単調に増加している（WDDM 予算やタイル上限到達）。⑥ = 同じ範囲の無限反復・デッドロック・OOM 分割収束不能・フィルタ不足の停滞。
- ② 疑い時は入力から検証フロンティアを引き直し、`--exact-audit` や独立再計算で再 proven する。既存 PASS も unsound なテストが偽 proven を作りうるため鵜呑みにしない。

# 完了条件

以下が全て揃って「修正完了」。1 つでも欠けたら `in_progress` のまま：

- 真因の特定根拠が実測値（ログ・工程別時間・件数/SHA-256 一致）で報告に含まれている。
- sentinel test（修正を revert すると fail する単体または回帰テスト）が追加され、確認済み。
- Bazel テスト群の PASS / FAIL 数が報告に含まれている（未実施の GPU 試験や環境制約は明記し、未実行を成功扱いしない）。
- 性能に関わる修正は同一条件での前後比較（wall 時間・工程別内訳・関係式/証明書一致）が含まれている。
- fail を「範疇外」「別の真因」で分離して closed にしない。検証空白（合成データのみ・GPU 未実測・SKIP）はバグ不在を保証しない — 空白を埋めるテスト追加または真因対処で応答する。
