# ADR-0003: 段階別のデータ表現・所有権・不変条件（#26 / ARCH-03）

- 状態: **実装済み（Bazel `:stage_contracts` / `//:stage_contracts_unit`）**
- 作成日: 2026-12-25
- 関連: #26 (ARCH-03), #31 (ADR-0001), #32 / #42 (ADR-0002), #41（順序非依存・厳密 dedup）

## 背景

ADR-0001（#31）で責務境界と依存の向きを定義したが、各パイプライン段階（Sieve → Norm → Strip → Cofactor → Verification → GF(2) LA / Dependency History）をまたぐデータ表現・所有権・解放タイミング・状態遷移・外部メモリ永続化の契約が型レベルで固定されていなかった。特に次の課題が存在した。

1. **対称 limb 幅によるメモリ膨張**: 有理側 `L0` と代数側 `L1` の非対称性（例: `L0=4, L1=16`）を無視して `2 * max(L0, L1)` を確保すると、GPU/ホスト間で最大 37.5% の帯域・容量浪費が生じる。
2. **暗黙の 32-bit 上限**: 候補 CSR オフセット、行列の行・列・nnz インデックス、および `DependencyHistory` の relation ID に 32-bit 上限が混入すると、大規模入力（M2/c130+）で静かな切り詰めやオーバーフローが発生する。
3. **死んだバッファの残留**: ふるいスコアバッファや未除算ノルム配列が次段階（補因子分解）まで生存すると、単一 GPU のピーク working set が不必要に膨らむ。
4. **状態遷移とエラー境界の曖昧さ**: `PENDING` / `WIDE_PENDING` の未完了項目が検証境界を越える危険や、`ARITH_ERROR` が `REJECT` / `CPU_FALLBACK` へ黙殺される危険を型・契約で封じる必要がある。
5. **順序非依存の正規結合（#41）**: タイル・チャンク・ワーカーの完了順序、ストライプ分割、障害リトライ、および再開（resume）によって最終 relation 集合が変わらないことを不変条件として明文化する。

本 ADR は Single-GPU First / Bazel Native 方針に従い、`src/stage_contracts.hpp` に自己検証付きの C++20 契約群を定義する。

## 依存の向きと Bazel 境界

`:stage_contracts` は `:core`（`core.hpp`, `wide.hpp`, `limbs.hpp`, `filter.hpp`）のみに依存し、`@boost.multiprecision`・`:gpu_kernels`・`:verification`・`:relation_store` には依存しない。これにより、ADR-0001 の非循環グラフを保ったまま全モジュールから共通契約として参照できる。

```mermaid
flowchart LR
    S1["Stage 1: SieveCandidate\n(tile_id, pos, a, b)"]
    S2["Stage 2: ExactNormBatch<L0, L1>\n(move-only, L0+L1 packed)"]
    S3["Stage 3: StrippedResidual\n(AoS/SoA, u64 CSR hits)"]
    S4["Stage 4: CofactorBatch64 / 128\n(CofactorStatus DAG)"]
    S5["Stage 5: VerifiedRelation\n(immutable, CPU hook, canonical_union)"]
    S6["Stage 6: GF2SparseMatrix +\nBitPackedVector + DependencyHistory"]

    S1 --> S2
    S2 -- "move + release()" --> S3
    S3 -- "release_sieve_buffers()\nrelease_norms()\nassert_released()" --> S4
    S4 -- "ACCEPTED only\n(no PENDING / ARITH_ERROR)" --> S5
    S5 -- "canonical_union() (#41)" --> S6
```

## 段階別データ契約・所有権・寿命

### Stage 1: `SieveCandidate`

| 項目 | 契約 |
|---|---|
| 表現 | `uint64_t tile_id`, `uint32_t pos`, `int64_t a`, `uint64_t b` |
| 論理 ID | `WorkUnitId = (tile_id, special_q, root, row_index)` とタイル内位置 `pos` で一意識別 |
| 正規化キー | `CanonicalRelationKey{int64_t a, uint64_t b}`（辞書順全順序 + SplitMix64 ハッシュ） |
| 不変条件 | `b > 0` かつ `gcd(|a|, b) == 1`（`is_coprime()` / `validate()`）。負の `b` を持つ格子点 `(a, b)` は `(-a, |b|)` に正規化する。`b < 0 && a == INT64_MIN` は符号反転不能なため UB を起こさず即座に拒否する。`a == INT64_MIN` かつ奇数 `b`（例: `b = 1, UINT64_MAX`）は正当な正規キーとして受理する。`to_candidate()` は `b > INT64_MAX` を静かに切り詰めず `std::overflow_error` を送出する。 |
| タイル整合性 | `validate_in_tile(Tile)` で `pos < w * h` および `point(t, pos)` との符号正規化一致を検証する。 |

### Stage 2: `ExactNormBatch<uint32_t L0, uint32_t L1>`

| 項目 | 契約 |
|---|---|
| 表現 | コンパイル時・実行時検査済みの片側 limb 幅 `L0 >= 1`, `L1 >= 1`。候補ごとに `L0 + L1` limbs（side 0: `[0, L0)`, side 1: `[L0, L0 + L1)`）をパック格納する。 |
| 容量削減 | 対称格納 `2 * max(L0, L1)` に対する削減量を `uncompressed_bytes()`, `compact_bytes()`, `saved_bytes()`（および `constexpr` 静的版）で厳密計算する。 |
| 所有権・寿命 | **Move-only**（コピー禁止）。move 後の元オブジェクトは即座に空・`released_ = true` となり、誤用アクセスは `std::logic_error` を送出する。次段階へ渡した後は `release()` で backing vector の capacity を 0 解放し `assert_released()` で保証する。非同期読み取り専用タスク（監査・統計等）には `std::move(batch).freeze_snapshot()` により `std::shared_ptr<const ExactNormBatch<L0, L1>>` を渡す。 |
| `WideBatch` 変換 | `from_wide_batch()` / `to_wide_batch()` / `matches_wide_batch()` を提供。`WideBatch` 側の limb 幅が `L0` または `L1` を超える場合、上位 limb がすべて 0 であれば無損失にパックし、1 つでも非零であれば **静かに切り詰めず `std::overflow_error` を送出** する。 |

有効 limb 幅による 1 候補あたりバイト数削減（`uint32_t` = 4 B/limb）:

| 構成 `(L0, L1)` | 対称 `2 * max(L0, L1)` | 契約 `L0 + L1` | 削減バイト/候補 | 削減率 |
|---|---:|---:|---:|---:|
| `(2, 4)` | 32 B | 24 B | 8 B | 25.0% |
| `(4, 8)` | 64 B | 48 B | 16 B | 25.0% |
| `(4, 16)` | 128 B | 80 B | 48 B | 37.5% |

### Stage 3: `StrippedResidual`

| 項目 | 契約 |
|---|---|
| 表現 | 明示的な片側幅 `limbs0`, `limbs1`、`StorageLayout`（`AoS` / `SoA` 相互変換 `convert_layout()`）、候補ごとの `ResidualCandidateStatus`（`Active`, `RejectedByBound`, `ZeroNorm`, `LimbOverflow`）。 |
| CSR ヒット | `std::array<std::vector<uint64_t>, 2> hit_offsets`（64-bit オフセットにより 32-bit 要素数上限を撤廃）および `hit_primes`（全素数 `>= 2`）。`off.size() == n + 1`, `off.front() == 0`, 単調非減少, `off.back() == hit_primes.size()` を `validate()` で強制。 |
| 早期解放契約 | Stage 1/2 の中間バッファ（`sieve_score_buffer_`, `raw_norm_buffer_`）に対し、**Stage 4 へ渡す前に必ず `release_sieve_buffers()` と `release_norms()` を呼ぶ**。両者は `std::vector<T>().swap(...)` で capacity=0 解放を保証し、`assert_released()` / `assert_ready_for_cofactoring()` / `freeze_snapshot()` は未解放または非零 capacity を検出すると `std::logic_error` で拒否する。 |
| 所有権 | Move-only + `freeze_snapshot()` による `std::shared_ptr<const StrippedResidual>` 読み取り専用共有。 |

### Stage 4: `CofactorBatch64`, `CofactorBatch128`, `CofactorStatus`

| 項目 | 契約 |
|---|---|
| ビット幅分離 | `CofactorBatch64` は `1..2 limbs`（1..64 bit、0 および `> 2 limbs` は拒否）、`CofactorBatch128` は `3..4 limbs`（65..128 bit、`<= 2 limbs` は `CofactorBatch64` へ送るべきエラー、`> 4 limbs` は `std::overflow_error`）。 |
| 生ステータス対応 | `cofactor_status_from_raw(raw, max_k)` が `src/wide.hpp` の `COF_STATUS_PENDING` / `COF_STATUS_WIDE_PENDING` / `COF_STATUS_REJECT` / `COF_STATUS_FALLBACK` / `COF_STATUS_ARITH_ERROR` および `0..max_k` (`ACCEPTED`) へ厳密変換し、未知値は例外送出。 |
| 証明書 | `CofactorCertificate{factors, max_factors, large_prime_bound}`。`ACCEPTED` 遷移時に全因子の決定的素数判定（`gnfs::prime`）、上限判定、および厳密積検証（64-bit オーバーフロー検出・128-bit は `high_mul` による完全移植可能 128-bit 積検証）を通過しなければ遷移を拒否する。 |
| 終了・エラー保証 | `assert_no_arith_errors()` は 1 件でも `ARITH_ERROR` が含まれれば例外送出し黙殺を禁止する。`assert_all_resolved()` は `PENDING` / `WIDE_PENDING` の残存を禁止する。 |

#### `CofactorStatus` 状態遷移図（非循環 DAG）

```mermaid
stateDiagram-v2
    [*] --> PENDING: 64-bit residual
    [*] --> WIDE_PENDING: 65..128-bit residual
    PENDING --> WIDE_PENDING
    PENDING --> CPU_FALLBACK
    PENDING --> ACCEPTED
    PENDING --> REJECT
    PENDING --> ARITH_ERROR
    WIDE_PENDING --> CPU_FALLBACK
    WIDE_PENDING --> ACCEPTED
    WIDE_PENDING --> REJECT
    WIDE_PENDING --> ARITH_ERROR
    CPU_FALLBACK --> ACCEPTED
    CPU_FALLBACK --> REJECT
    CPU_FALLBACK --> ARITH_ERROR
    ACCEPTED --> [*]
    REJECT --> [*]
    ARITH_ERROR --> [*]
```

- `valid_cofactor_transition(from, to)` は `constexpr` で上記エッジのみを許可する（自己遷移・逆遷移・終端状態からの脱出はすべて禁止）。
- **検証境界の絶対規則**: `PENDING`, `WIDE_PENDING`, `CPU_FALLBACK`, `REJECT`, `ARITH_ERROR` のいずれも `VerifiedRelation` へは越境できない。特に `ARITH_ERROR` は常に `std::logic_error` として伝播し、黙殺・降格を許さない。

### Stage 5: `VerifiedRelation` と `canonical_union()`（#41）

| 項目 | 契約 |
|---|---|
| 不変性 | 全メンバは private で変更メソッドを持たない。生成は検証済みファクトリ `VerifiedRelation::create(...)` または `VerifiedRelation::from_cofactor_outcome(...)` のみに限定される。 |
| 表現 | 正規キー `CanonicalRelationKey{a, b}`、昇順ソート済みの任意 64-bit 素因子列 `std::array<std::vector<uint64_t>, 2>`、および由来記録用の `origin_tile_id`（正規等価性 `canonical_equal` / `operator==` には含めない）。 |
| 独立 CPU 検証フック | 生成時に非 null の `CpuVerifierHook` を必須とし、全素因子の決定的素数検査 (`gnfs::prime`) 後に独立した CPU ノルム・積検証を実行する。`:core` 単体でも多倍長 limb 積照合を行う `verify_factors_match_norm_limbs()` を提供する。 |
| `#41` 正規結合不変条件 | `canonical_union(shards)` は任意順序・任意チャンク分割・重複リトライ・再開後のシャード群から正規 `(a, b)` キー昇順・厳密一意な `std::vector<VerifiedRelation>` を構成する。同一 `(a, b)` に矛盾する素因子列が存在した場合は即座に `std::logic_error` を送出する。重複統合時は最小の `origin_tile_id` を採用し、出力は並び替え・分割・リトライ・再開に対してビット一致で不変となる。 |

### Stage 6: `BitPackedVector`, `GF2SparseMatrix`, `DependencyHistory`

Single-GPU First / Bazel Native 改訂に対応し、後段フィルタ・線形代数・依存展開のすべてのインデックスを **完全 64-bit (`uint64_t`)** とする。

1. **`BitPackedVector`**:
   - 明示的 `uint64_t bit_length` と 64-bit ワード配列 `words_`（長さ `ceil(bit_length / 64)`）。
   - **末尾ビットゼロ化不変条件**: `bit_length % 64 != 0` のとき最終ワードの上位未使用ビットは常に 0。`from_words()` / `validate()` は非零末尾ビットを即座に拒否する。
   - `xor_inplace()`, `dot_gf2()`, `popcount()`, `is_zero()`, `release()`, `assert_released()` を提供。
2. **`GF2SparseMatrix`**:
   - CSR 表現（`uint64_t num_rows, num_cols`, `std::vector<uint64_t> row_offsets, col_indices`）。32-bit 行列上限を完全に排除。
   - `validate()` は `row_offsets.size() == num_rows + 1`, `front == 0`, `back == nnz`, 単調非減少、各行内列インデックスの狭義単調増加（重複なし・整列済み）および `< num_cols` を検証する。
   - `matvec_gf2()`, `is_kernel_vector()`（syndrome == 0 かつ既定で非零要求）、および `num_cols > 2^32` の疎サポートに対しても密ベクトルを確保せず kernel 検証できる `is_kernel_support()` を提供。
   - **外部メモリ用バイナリ直列化形式（Magic `GNFSGF2M`, Version `1`, Little-Endian）**:
     - Header (40 B): `magic[8]` + `version(u32)` + `flags(u32=0)` + `num_rows(u64)` + `num_cols(u64)` + `nnz(u64)`
     - Payload: `row_offsets[num_rows + 1]` (u64 LE) + `col_indices[nnz]` (u64 LE)
     - Trailer (8 B): ヘッダ＋ペイロード全体の FNV-1a 64-bit 整合性タグ
     - 復元時はマジック・バージョン・予約フラグ・上限・整列サイズ・チェックサムを検証した上で `validate()` を再実行し、チェックサム再計算済みの構造改ざんや巨大ヘッダによる OOM 攻撃（段階的読込で即座に truncation 検出）も確実に拒否する。
3. **`DependencyHistory`**:
   - 行列列インデックス（`uint64_t`）から論理 `VerifiedRelation` ID（`uint64_t`、32-bit 上限なし）への非循環 XOR マージ DAG。
   - `validate()` はすべてのマージノード `(lhs, rhs)` について `lhs < node_id && rhs < node_id`（厳密 DAG 非循環性）と列バインディング範囲を強制する。
   - `expand_node()` / `expand_column()` / `expand_kernel_vector()` は逆トポロジカル最大ヒープにより共通部分式を GF(2) キャンセルしながら一意・昇順の 64-bit relation ID 列へ展開する。
   - **外部メモリ用バイナリ直列化形式（Magic `GNFSDEPH`, Version `1`, Little-Endian）**:
     - Header (40 B): `magic[8]` + `version(u32)` + `flags(u32=0)` + `num_leaves(u64)` + `num_merges(u64)` + `num_cols(u64)`
     - Payload: `leaf_relation_ids[num_leaves]` + `merge_nodes[num_merges * 2]` + `column_nodes[num_cols]`（すべて u64 LE）
     - Trailer (8 B): FNV-1a 64-bit 整合性タグ + 復元後 `validate()` による DAG 非循環性検証。

## 検証計画と形式検証（Lean）の位置づけ

- **単体テスト（`tests/stage_contracts_unit.cpp` / `//:stage_contracts_unit`）**:
  - `ExactNormBatch<2,4>`, `<4,8>`, `<4,16>` のコンパイル時・実行時容量削減検証および上位 limb オーバーフロー拒否。
  - Move-only 所有権（コンパイル時 `static_assert`）、move 後の空状態、`release()` による 0-capacity 解放、`StrippedResidual` の上流バッファ未解放拒否、および `std::shared_ptr<const ...>` スナップショットの並列マルチスレッド読み取り安全性。
  - `math_core` / `verification` / `WideBatch` とのラウンドトリップ・ゼロ差分検証（ストライプ分割 + `canonical_union` を含む）。
  - 境界値（`INT64_MIN`, `INT64_MAX`, `b == 0`, `b == UINT64_MAX`）、`CofactorStatus` 6×6 全遷移、`PENDING`/`WIDE_PENDING`/`ARITH_ERROR` の検証境界遮断、`BitPackedVector` 末尾ゼロ化、`GF2SparseMatrix` 64-bit インデックス空間・syndrome 検証・各種破損/切り詰め/OOM 攻撃ヘッダ拒否、`DependencyHistory` 64-bit ID・ダイヤモンド DAG キャンセル・破損拒否。
- **形式検証（Lean 4）の扱い**:
  - 本リポジトリの `proofs/` には Lean 4.19.0（`lean-toolchain`）による `GNFS.lean`, `Mem02.lean`, `Pipeline.lean`, `Postprocess.lean` が存在するが、現在の実行ホストには `lean` バイナリがインストールされていない。
  - 未コンパイルの Lean ファイルや `sorry` を追加しない方針に従い、本契約（`CofactorStatus` DAG の停止性・非循環性、`canonical_union` の置換/重複不変性、`BitPackedVector` 末尾ビット不変条件）の Lean 形式証明は **明示的に延期（deferred）** とし、Lean 実行環境が整った後続 PR で `proofs/` へ追加する。
