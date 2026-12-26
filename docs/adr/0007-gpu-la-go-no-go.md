# ADR-0007: 線形代数バックエンド分離契約（#29）と単一 GPU GF(2) LA の実測採否判断（#34）

- 状態: **確定（Accepted — #29 契約確立、#34 自前単一 GPU GF(2) LA は c130 実測ゲートに基づき見送り）**
- 日付: 2026-12-26 JST
- 関連: #29 #34 #42 #44 #46、ADR-0002、ADR-0003、ADR-0006

## 1. 線形代数バックエンド分離と交換契約（#29）

大規模後段の線形代数（LA）を収集・フィルタ・平方根から明確に分離し、同一の GF(2) 疎行列を複数バックエンドで独立検証・差し替え可能とする契約を `tools/la_backend.py` と `src/stage_contracts.hpp`（ADR-0003）で確立した。

### 交換スキーマと検証契約
- **行列交換契約**: Msieve 縮約行列（`job.dat.mat`, `rows × cols`, `dense_rows`, `nnz`, `matrix_sha256`）を正準表現とし、以下を相互変換・照合する：
  - CADO 転置バイナリ形式（`matrix.bin`, `matrix.rw.bin`, `matrix.cw.bin`）
  - ADR-0003 64-bit CSR バイナリ形式（`GNFSGF2M` v1 + FNV-1a チェックサム）
- **依存関係・履歴契約**: 64-bit ビットパック依存ベクトル（`cols × 8` bytes、`dep_sha256`）と `job.dat.cyc` サイクル履歴を保持し、どのバックエンドの出力に対しても元の行列上で **独立 GF(2) 核検証（`M * v == 0`, `nonzero_vectors`, `rank`）** と **同一 cycle map による平方根・因数積検証（`prod(factors) == N`）** を必須とする。
- **統一バックエンド抽象（`tools/la_backend.py:LaBackend`）**:
  1. `NativeGaussOracle`: 小規模行列向けの独立 GF(2) 消去オラクル（Docker 不要、fill-in 比・RSS・時間出力）。
  2. `MsieveLanczosBackend`: 本番既定の Docker 不要 Block Lanczos（`-nc2` / `-ncr`、チェックポイント検証・独立 `Av=0` 検証内蔵）。
  3. `CadoBwcBackend`: 比較参照用の任意 Docker バックエンド（CADO CPU BWC および Cognition GPU BWC に対応）。

## 2. 単一 GPU GF(2) LA（#34）の実測に基づく採否判断

### 判定基準（#23 / #34 / `docs/budgets/m1-m2-budget.json`）
自前単一 GPU Block Wiedemann / Block Lanczos 実装に着手するゲート条件は以下のいずれか：
1. **E2E 時間比率ゲート**: 非重複 E2E 壁時計時間に占める LA 比率が **20% 以上**。
2. **容量・正当性ゲート**: 既定バックエンド（Msieve CPU）がホスト RAM 予算・独立 `Av=0` 正当性・中断再開のいずれかを満たさない。
3. **WDDM #46 適合**: 実装する場合は 1 ディスパッチあたり `p99 <= 250 ms` / `max <= 1000 ms`（行チャンク分割 SpMV）を満たす必要がある。

### 実測根拠（Windows 11 / RTX 4090 24 GiB / 16T CPU）

| 入力規模 | 非重複 E2E 合計 | LA 時間（Msieve） | **LA 比率** | Msieve LA Peak RSS | 同一行列 CADO CPU / Cognition GPU |
|---|---:|---:|---:|---:|---:|
| RSA-110（c110, ADR-0004） | 1,147.0 s | 46.6 s | **4.1%** | < 200 MB | — |
| **c130（20.2M unique, 940k 行列）** | **4,930.6 s** | **573.1 s**（純 LA 518.3 s） | **11.62%** | **458.9 MB**（予算 24 GiB の 1.9%） | 1,237.0 s（1.42 GB） / **151.2 s**（1.37 GB） |

- **非重複 E2E 内訳（c130, `validation/issue44/e2e_baseline.json`）**: 収集 **42.98%**（2,119.3 s）、SQLite dedup **31.14%**（1,535.2 s）、LA **11.62%**（573.1 s）、filter **5.20%**（256.4 s）、sqrt **3.33%**（164.2 s）、polyselect **2.90%**（143.0 s）、import **2.82%**（139.3 s）。
- **正当性・再開**: Msieve LA は `syndrome_zero = true`（`rank = 30`）、`prod(factors) == N`、および実 c130 中断再開（`dim = 200,059`, ロスト反復 0, オーバヘッド **+0.33%**）を全項目通過。
- **自動ゲート評価（`tools/e2e_report.py`）**: `gates.issue_34.verdict = "defer_cpu_sufficient"`。仮に自前 GPU LA で Cognition 並みの **151.2 s**（3.4× 高速）を達成しても c130 E2E 短縮は **8.5%** に留まる一方、収集＋dedup が **74.1%** を占める。

### 結論（見送り・再着手トリガー固定）
- **判断**: 単一 GPU GF(2) LA の自前実装は **現段階で見送り（Defer）** とし、M1・c130 規模ではネイティブ Msieve Block Lanczos を既定維持する。
- **再着手トリガー（M2 以降）**: 以下のいずれかが実測で確認された場合にのみ、ADR-0006（`src/bounded_matrix.hpp` の 4 段圧縮 SpMV ルートと WDDM 行チャンク分割）および #29 契約（`tools/la_backend.py`）の背後に自前単一 GPU SpMV / Block Wiedemann を実装する：
  1. M2 規模（例: RSA-155+、行列 3M〜10M 行超）で **LA が非重複 E2E の 20% 以上** を占める。
  2. Msieve CPU LA がホスト RAM 予算（24 GiB）または `uint32` relation ID 制約を超過する。
  3. 同一行列で Cognition GPU 参照（151.2 s 実績）相当の 3× 以上の LA 高速化が E2E 全体で 10% 以上の短縮をもたらし、かつ WDDM #46（`p99 <= 250 ms`, `max <= 1000 ms`）を満たすことが試作で実証される。
