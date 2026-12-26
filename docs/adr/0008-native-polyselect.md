# ADR-0008: ネイティブ大規模多項式選択（Msieve r1136 Kleinjung）の採用と CADO 差分（#39）

- 状態: **確定（Accepted — 200-bit 超 N-only 実行の既定バックエンドとして採用、CADO は任意比較参照）**
- 日付: 2026-12-26 JST
- 関連: #39, #30, #42, #32, #23（#43 ライセンスは所有者方針により引き続き保留。新規外部ソースの同梱なし）

## 決定

既存のビルド時取得済み `@msieve//:msieve`（公式 SVN `trunk@r1136`、追加の外部コード取り込みゼロ）に内蔵されている Kleinjung stage 1 + stage 2（size optimization / joint root sieve / skewness / Murphy E）を、`bazel run //:gnfs -- <N>` における 200-bit 超の **Docker 不要・既定ネイティブ多項式選択バックエンド**（`--polyselect-backend msieve`）として採用する。

- 外部 `--poly-file` 互換入力と Docker 経由の `--polyselect-backend cado` 比較参照経路はそのまま維持する。
- `third_party/msieve/portability.patch` の `common/driver.c` を最小拡張し、多項式選択単独実行（`-np` / `-np1` / `-nps` / `-npr`）が `MIN_NFS_BITS = 264`（80 桁）未満の 61〜79 桁（201〜264 bit）でも MPQS へ逸れず NFS 多項式選択を実行するようにした。
- `tools/polyselect.py` に外部依存なしの共通パラメータ Murphy E 評価器（`score_polynomial`: Patterson–Rumsey 級数による Dickman $\rho(u)$・アフィン＋射影根の `alpha`・歪み L2 ノルム・512 点動径積分）を実装し、Msieve / CADO / base-m / 外部 `--poly-file` を同一 `(Bf, Bg, area)` 条件で横並び評価できるようにした。
- 選択候補は全件について独立な共通根検証 `F(-Y0/Y1) ≡ 0 (mod N)`、原始性・`gcd(Y1, N) = 1`・正の主係数検査、およびネイティブ `gnfs_native --poly-file <cand> --plan` の既約性証人チェックを通過したもののみ採用する。

## Msieve と CADO-NFS の明確な差分

| 項目 | Msieve r1136 ネイティブ（既定） | CADO-NFS（Docker 比較参照） |
|---|---|---|
| 実行環境 | Windows / Linux ネイティブ（Bazel、Docker 不要） | Docker イメージ（`cado-nfs-local`） |
| 探索アルゴリズム | Kleinjung stage 1 + stage 2 統合（joint CVP / root sieve） | `polyselect`（size opt）→ `polyselect_ropt`（`-ropteffort 8`）の 2 段階 |
| 内部 Murphy E 定義 | 固定 pol51 互換定数（`Bf=5e6, Bg=1e7, area=1e16`, `B_alpha=2000`） | ジョブ固有 `(Bf=lp, Bg=lp, area=width*height*q_min)` |
| 桁数別既定次数 | 100 桁未満: 4 次（calibrated table 80..125 桁）、100..219 桁: 5 次、220 桁以上: 6 次 | `settings['degree']` または `params.c*` 準拠 |
| 共通比較方法 | 本リポジトリの `score_polynomial(poly, Bf=lp1, Bg=lp0, area=w*h*q_min)` で同一条件再採点（CADO `MurphyE` との実測差 `< 0.1%`） | 同左 |
| GPU 並列化方針 | CPU 並列（全工程比 1〜3% の選択時間で十分高品質なため GPU 移植は行わず全工程費用で最適化） | CPU 並列 |

## 未知入力による実測評価（2026-12-26 JST、RTX 4090 / 20T）

既知の RSA-129 等は使わず、新規固定 seed で生成した 2 つの未知半素数（`holdout-c90` 298-bit / `holdout-c130` 431-bit、`validation/issue39/polyselect_eval.json`）で Msieve ネイティブ・CADO Docker・base-m を比較した。

### 1. 未知 c90（298-bit、25s 選択予算 — フル E2E 完走検証済み）

| バックエンド | 選択時間 | 次数 | 共通 Murphy E | `alpha` | `skew` | 同一条件 400 タイル収率（unique/s） | フル E2E 合計（多項式選択込み） | Docker 不要 |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| **Msieve ネイティブ（既定）** | 32.3 s | 4 | **4.047e-06** | −5.271 | 6.09e5 | **13,781.6 /s**（17,673 件、+21.6% vs CADO） | **208.5 s**（収集 47.2 s、因数積=N PASS） | **Yes** |
| CADO-NFS（Docker） | 14.5 s | 5 | 2.557e-06（CADO 報告 2.559e-06） | −5.882 | 9.20e2 | 11,336.0 /s（14,708 件） | 244.0 s（選択 14.5 s + E2E 229.6 s、収集 79.6 s） | No |
| ネイティブ base-m | 0.02 s | 5 | 8.799e-08 | +0.781 | 4.0 | 328.6 /s（379 件、Msieve の 1/41.9） | — | Yes |

- `bazel run //:gnfs -- <N_90> --polyselect-backend msieve --poly-seconds 25 --poly-seed 39` により、**`--poly-file` なし・Docker なし**で `520384181480474003977103402461873890484262071 × 666527967574730240161161759251697571913693081 == N` の完全因数分解を完走（行列 `81,270 × 81,504`, nnz `7.51M`, `syndrome_zero=true`, Peak RSS `317.3 MB`）。

### 2. 未知 c130（431-bit、90s 選択予算 — 段階実測、フル完走ではない）

| バックエンド | 選択時間 | 次数 | 共通 Murphy E | `alpha` | `q=250k` 500 タイル（unique/s） | `q=1.0M` 500 タイル（unique/s） | 対 base-m 倍率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Msieve ネイティブ（既定）** | 91.3 s | 5 | **3.414e-06**（`msieve_e=7.15e-11`） | −6.030 | **25,521.8 /s**（77,705 件） | **16,181.4 /s**（48,788 件） | **102.4× / 100.2×** |
| CADO-NFS（Docker） | 82.9 s | 5 | **3.675e-06**（CADO 報告 3.677e-06） | −7.329 | 28,212.4 /s（88,629 件） | 20,083.9 /s（59,954 件） | 113.2× / 124.4× |
| ネイティブ base-m | 0.02 s | 5 | 4.722e-08 | +0.345 | 249.2 /s（587 件） | 161.5 /s（380 件） | 1.0× |

- c130 の 90 秒枠では CADO `-ropteffort 8` がやや深い `alpha = -7.33`（Msieve `-6.03`）に到達し収率で 10〜19% 上回る一方、Msieve ネイティブは **Docker 不要で base-m の 100 倍超の収率**を達成し、c90 では CADO を上回る収率・E2E 時間（−14.6%）を示した。

## 制約と検証証跡

- Msieve の多項式選択は 1024-bit 以下・次数 4〜6（100 桁未満は 4 次を自動選択、60〜79 桁・80〜99 桁は安全に下側外挿＋stage2 緩和リトライ）。
- 回帰テスト: `//:polyselect_unit`（Dickman $\rho$・`alpha`・共通 Murphy E・Msieve `.p`/`.fb` パース・Docker 非依存デフォルト・実 Msieve `-np` 65 桁スモーク）を CPU CI（Linux/Windows）へ組み込み済み。
- 証跡: `validation/issue39/polyselect_eval.json`、`holdout_c90_{msieve,cado}.poly`、`holdout_c130_{msieve,cado}.poly`。
