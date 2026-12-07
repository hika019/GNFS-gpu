# Issue #17 (MEM-05) 実測レポート — 側別残余圧縮・生存候補 compaction・32bit 因子格納

## 概要

- **比較対象**: `master` (`c6e4bf5`) vs `feat/issue17-residual-cert-compaction` (`0cc74ed`)
- **環境**: WSL2 Ubuntu 26.04.1 LTS (Linux 6.6.87.2-microsoft-standard-WSL2), RTX 4090 (24 GB), CUDA 13.0.2 NVRTC (warm CUBIN cache, `CUDA_CACHE_DISABLE=1`)
- **再現コマンド**: `python3 validation/issue17/measure.py --base <master_bin> --new <issue17_bin> --runfiles <runfiles_dir> --out <tmp> --json-out validation/issue17/measurements.json --rounds 3`
- **実測データ**: `validation/issue17/measurements.json`

## 変更内容

1. **filter → compact 境界での側別残余 limb 圧縮 (`L0`, `L1`)**:
   - `bound` から側別の有効 limb 数 `L_s = max(1, ceil(bit_length(bound_s) / 32))` を算出し、`wide_output` で `2*L` → `L0 + L1` へ checked conversion（`j >= L_s` に非ゼロ limb があれば `error` フラグをセットしホストで `std::logic_error` 送出）。
   - `cof_load` / `cof_load128` および全補因子カーネル (`cof_quick`, `cof_coop`, `wide_cofactor`, `cof_wide_quick`, `cof_wide_hist`, `cof_wide_order`, `cof_wide_split*`) を非対称 `(L0, L1)` 対応化。
2. **補因子ステージの座標圧縮 (`Candidate` 24B → `pos` 4B)**:
   - 補因子ステージが使用するシードは `pos` のみのため、`wide_output` 以降は `V pos` のみ保持し、D2H 後にホスト側 `point(t, pos)` で `(a, b)` を完全再構成（`verify()` で既存通り検証）。
3. **checked 32-bit 補因子格納 (`lpb <= 32`)**:
   - 両側の `lp <= 2^32` のとき `fac` を `uint32_t` (`V`) で確保・転送し、デバイス書き込み時に `p > UINT32_MAX` を検査して超過時は `COF_ARITH_ERROR` を記録（`lpb > 32` では従来通り `uint64_t` を使用、64-bit special-q は別経路のまま維持）。
4. **生存候補 compaction (`cof_keep` + `scan` + `cof_compact`) とエラー保全**:
   - 通常モード（`!o.audit && !exact_audit`）では、accepted / CPU fallback (`UINT32_MAX`) / `COF_ARITH_ERROR` (`UINT32_MAX - 5`) のみを GPU 上で `nk` 件へ compact してから D2H。`hit_sizes`/`hit_compact` も直接 `[0..nk]` へ詰める。
   - 既存バグ修正: 片側が `COF_ARITH_ERROR` でもう片側が reject (`UINT32_MAX - 1`) の場合に従来 `cof_keep` が候補を落としてエラーを隠蔽していた問題を修正し、`COF_ARITH_ERROR` を無条件に保持・ホスト側で即座に例外送出するように変更。
   - `--audit` / `--exact-audit` は従来通りフィルタ通過全件 (`no`) を保持し、CPU 参照比較および `missed_by_sieve` / `missed_by_cofactor` 分類を維持。

## 正当性検証

- **単体・結合・E2E テスト (15/15 PASS, `--nocache_test_results`)**:
  - `//:unit`, `//:wide_unit`, `//:advanced_unit`, `//:bench_unit`, `//:kernel_timing_unit`, `//:progress_e2e`, `//:nvrtc_smoke`
  - `//:gpu128_unit`（非対称 `(L0=2, L1=4)` の `wide_output` checked conversion / 高位 limb 非ゼロ検出、`fac32=1` での 31-bit 成功・33-bit オーバーフロー検出、`cof_keep` / `cof_compact` での fallback および `COF_ARITH_ERROR + reject` 保全テストを追加）
  - `//:bitmap_gpu`, `//:fused_gpu`, `//:entry_gpu`, `//:inflight_gpu`, `//:advanced_gpu`, `//:native_wide_e2e`, `//:gpu_e2e`
- **A/B 全 4 ワークロードでの出力一致**:
  - 全ラウンドおよび timing 実行で `ordered_certificates_sha256`、`unique_sha256`、`unique_relations`、`raw_relations`、`progress_residual_candidates`、`progress_gpu_cofactor_sides`、`progress_gpu_rejected_sides` が `master` と **100% 完全一致**。

## A/B 実測結果（インターリーブ n=3、中央値 [min, max]）

入力はすべて RSA-129 + `polys/rsa129.poly`, `B=6,000,000`, `q=1,000,000..1,003,000`, `inflight=6`。

| ワークロード | 指標 | `master` (`c6e4bf5`) | `#17` (`0cc74ed`) | 変化 |
|---|---|---|---|---|
| **S3-8K**<br>(1760 tiles, 8192×4096, `k=2`, `lp=2^28`, `L0=2, L1=2`) | Wall time (s) | 9.355 [9.209, 9.425] | **8.611 [8.529, 8.643]** | **−7.95%**（レンジ非重複） |
| | unique rels/s (64,153 unique) | 6,858 | **7,450** | **+8.64%** |
| | `d2h_bytes` (MB) | 815.81 | **8.45** | **−98.96%** |
| | `ores` 論理残余合計 (MB) | 371.41 | **87.98** | **−76.31%** |
| | Host peak RSS (MB) | 162.1 [159.8, 162.5] | **152.3 [150.7, 152.4]** | **−6.06%** |
| | GPU `requested_peak` (MB) | 806.5 [806.5, 819.8] | 819.8 [793.3, 819.8] | +1.64%（レンジ重複） |
| | GPU `reserved_peak` (MB) | 1,252.7 | 1,253.4 | +0.06% |
| **S3-16K**<br>(440 tiles, 16384×8192, `k=2`, `lp=2^28`, `L0=2, L1=2`) | Wall time (s) | 5.768 [5.718, 5.785] | 5.665 [5.657, 5.922] | −1.79%（レンジ重複） |
| | `host_seconds` (s) | 0.791 [0.780, 0.805] | **0.752 [0.740, 0.770]** | **−4.94%** |
| | `d2h_bytes` (MB) | 1,156.38 | **11.39** | **−99.01%** |
| | `ores` 論理残余合計 (MB) | 538.56 | **122.37** | **−77.28%** |
| | Host peak RSS (MB) | 184.6 [180.6, 186.7] | **158.7 [158.3, 158.9]** | **−14.01%** |
| | GPU `requested_peak` (MB) | 2,712.7 [2,686.1, 2,712.7] | **2,403.1 [2,349.3, 2,416.4]** | **−11.41%** |
| | GPU `live_bucket_peak` (MB) | 3,933.4 [3,899.7, 3,933.4] | **3,430.4 [3,380.2, 3,447.3]** | **−12.79%** |
| | GPU `reserved_peak` (MB) | 4,550.1 | 4,551.8 | +0.04%（Pool 保持は #13 対象） |
| **wide_asym_32**<br>(160 tiles, 8192×4096, `k=3`, `lpb=28/28`, `mfb=56/84`, `L0=2, L1=3`, 32-bit `fac`) | Wall time (s) | 13.089 [12.922, 13.206] | 12.960 [12.728, 13.384] | −0.99%（レンジ重複） |
| | `host_seconds` (s) | 0.268 [0.262, 0.271] | **0.194 [0.193, 0.199]** | **−27.82%** |
| | `d2h_bytes` (MB) | 2,167.19 | **2.02** | **−99.91%** |
| | `ores` 論理残余合計 (MB) | 895.10 | **264.82** | **−70.41%** |
| | Host peak RSS (MB) | 372.7 [325.4, 385.6] | **147.6 [147.6, 147.8]** | **−60.39%** |
| | GPU `reserved_peak` (MB) | 5,068.0 | 4,985.7 | −1.62% |
| **wide_asym_64**<br>(32 tiles, 8192×4096, `k=3`, `lpb=33/33`, `mfb=64/96`, `L0=2, L1=3`, 64-bit `fac`) | Wall time (s) | 58.794 [57.786, 58.982] | 57.094 [56.796, 58.154] | −2.89%（僅差重複） |
| | `host_seconds` (s) | 0.395 [0.389, 0.403] | **0.280 [0.280, 0.289]** | **−28.92%** |
| | `d2h_bytes` (MB) | 3,011.29 | **11.80** | **−99.61%** |
| | `ores` 論理残余合計 (MB) | 1,234.58 | **369.25** | **−70.09%** |
| | Host peak RSS (MB) | 1,369.3 [1,200.2, 1,414.2] | **176.6 [174.6, 177.0]** | **−87.10%** |
| | GPU `reserved_peak` (MB) | 4,808.2 | 4,833.3 | +0.52% |

## compaction 前後バッファ同時存在（オーバーラップ）とピーク VRAM の評価

Issue #17 受入条件に基づき、定常出力サイズのみでピーク VRAM 削減を主張せず、compact 前後の同時存在量・時間およびプロセス全体のピーク VRAM を併記する。

| ワークロード | `filtered` → `kept` (生存率) | 単タイル `pre_peak` | 単タイル `post_peak` | 同時存在 `overlap_peak` | ホスト側同時存在時間 total / max | GPU `cof_compact` 実測 (`inflight=1`) |
|---|---|---|---|---|---|---|
| S3-8K | 5,498,568 → 64,177 (1.17%) | 584.4 KB | 8.6 KB | 591.1 KB (+1.1%) | 33.7 ms / 1.86 ms (1760 tiles) | — |
| S3-16K | 7,647,826 → 89,539 (1.17%) | 1,263.9 KB | 16.9 KB | 1,278.0 KB (+1.1%) | 17.8 ms / 7.24 ms (440 tiles) | 2.83 ms / 64 tiles（44 µs/tile; `certificate` 全体は 19.40 → 17.62 ms） |
| wide_asym_32 | 13,241,041 → 14,781 (0.11%) | 10.32 MB | 13.9 KB | 10.33 MB (+0.1%) | 42.7 ms / 13.57 ms (160 tiles) | — |
| wide_asym_64 | 18,462,570 → 78,086 (0.42%) | 25.85 MB | 124.2 KB | 25.96 MB (+0.5%) | 2.65 s / 1.47 s (32 tiles; ※1) | — |

- ※1 `wide_asym_64` のホスト側 overlap max (1.47 s) は、別ストリームの長時間 128-bit `cof_wide_split` カーネル実行中に `Pool::get` 内の `cuMemAlloc_v2` がドライバ待ちしたことによる（#46 / #13 領域）。
- **全体ピーク VRAM についての見解**: S3-16K では `requested_peak` が −11.41%、`live_bucket_peak` が −12.79% 低下した一方、S3-8K・wide_asym では sieve/resieve 段階のバッファおよび `Pool` の 2 冪ストリーム別 free list がピークを支配するため、`reserved_peak` はほぼ横ばい（−1.6% 〜 +0.5%）であった。`reserved_peak` の削減は次工程 **#13 (MEM-01)** で対応する。

## 未計測項目

- Windows ネイティブ環境での実測（本計測は WSL2 Linux + RTX 4090 で実施）。
- filtering 後行列サイズ / nnz・ディスク I/O・チェックポイント再開オーバーヘッド（出力シャードが `master` と完全同一のため変化なし；後段工程は未実行）。
