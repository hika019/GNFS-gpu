# ADR-0001: 責務の境界と依存の向き（#31）

- 状態: **承認済み（2026-12-07、所有者承認）**
- 作成日: 2026-12-01 ／ 承認日: 2026-12-07
- 関連: #23 #24 #26 #27 #33 #37 #38 #41 #44

## 背景

`src/main.cpp` の1ファイルに、CLI・パラメータ決定・多項式・FB生成・タイル列挙・GPU投入・CPU検証・dedup・journal/shard保存・小規模後段が入っている。ある変更が別の責務に波及しやすく、#41のような「処理順序に依存する前提」が見えにくい。

#31のP0の範囲は、境界・依存の向き・最小の契約に合意するところまで。ファイルの全面的な再編は後続作業で、M1の完走を止めない。

## 決定（提案）

### 1. 6つの責務

| 責務 | 内容 | 現在の場所 |
|---|---|---|
| Planner | 入力からパラメータ・探索計画・資源予算を決める | `main()` 冒頭、`tools/gnfs.py` |
| Mathematical Core | 多項式、FB、格子、ノルム、補因子分解の純粋な計算（CPU参照） | `main.cpp` 前半、`core.hpp`、`cofactor128.hpp` |
| Execution Runtime | 作業単位のスケジュール、GPU/CPU投入、メモリ予算、キュー | `main.cpp` の `job`/`inflight`、`gpu.cpp` の `Pool` |
| Algorithm Backend | ふるい・補因子のGPU/CPU実装（差し替え可能） | `gpu.cpp`、`device_source.hpp`、`cpu_wide` |
| Verification | backendの出力を独立に検証して `VerifiedRelation` にする | `verify`、`verify_pool.hpp`、`--audit`、`--exact-audit` |
| Relation Store | 検証済みrelationの永続化、再開、正規化、dedup | `Journal`、`ShardWriter`、`tools/finish.py` |

### 2. 依存の向き

```text
Planner ──> Execution Runtime ──> Algorithm Backend ──> Mathematical Core
                    │                                         ▲
                    └──> Verification ────────────────────────┘
                    └──> Relation Store
```

- Mathematical Core は他のどれにも依存しない（CPUだけで動き、テストできる）。
- Verification は Mathematical Core だけを使う。**Algorithm Backend の結果を正解として使わない**（GPUのhitリストをoracleにしない、#20の方針）。
- Relation Store は Verification が出した `VerifiedRelation` だけを受け取る。backendの生データは受け取らない。
- Execution Runtime は単一デバイスの文脈を引数で受け取る。グローバルな「GPU 0」を前提にしない（#37の将来境界）。ただし単一GPUのhot pathに、分散のための間接層やコピーを入れない。

### 3. 最小の契約

**作業単位（論理ID）**
- `WorkId = (special-q, root, row_index)` と探索領域（格子基底、`lo`、`j0`、`w`、`h`）で決まる。乱数seedと出力ファイル名はWorkIdと候補位置だけから決める。実行順序・並列度・内部のchunk分割に依存させない（#24 #41）。

**VerifiedRelation**
- 正規化: `b > 0`、`gcd(a,b) = 1`。キーは `(a,b)`。
- 証明書: 両側の素因子の列（重複を含む）。各素因子が素数で、積が `|norm|` に一致することをVerificationが確認済み。
- 同じ `(a,b)` は複数のWorkIdから出てもよい。

**Relation Storeのコミットと重複**
- WorkIdごとに原子的に公開する（一時ファイル→rename）。公開済みのWorkIdは再実行しない。
- 重複の除去は `(a,b)` の厳密一致で、Store側か下流のfilterで行う。**収集側で「別のWorkIdが出したはず」という推測で捨てない**（#41）。推測による省略は、明示的な診断用の設定でのみ許可し、そのディレクトリをmanifestで区別する（`raw-v1`）。
- ローカルの `seen` のように「既にコミット済みのrelationと同じ」ことを確認できた場合だけ、その場で捨ててよい。
- 電源断への耐性（fsync）は現状保証しない。保証する場合は #38 で明記する。

**エラー**
- backendの算術エラー・overflow・予算超過は、黙って捨てずに件数を数えてログに出す。fallbackした場合も件数を残す。
- 未対応の大きさ（limb数、32bit index、128bit補因子など）は早い段階で明示的にエラーにする。切り詰めない。

### 4. 移行の進め方

1. 大規模な分割は行わない。各Issueで触る部分から、上の責務ごとにヘッダへ切り出す。
2. 最初の候補は Relation Store（`Journal`/`ShardWriter`）と Verification（`verify`）。#38・#33で触るため。
3. 切り出しのたびに、同じ入力・同じ領域でshardの内容（正規化(a,b)集合とハッシュ）が一致することを確認する。性能は #44 の計測で前後比較する。
4. CLIと再開形式の互換を保つ。変える場合はmanifestで区別し、移行手順を書く。

## 結果

- 良い点: #41のような順序依存の前提を契約として排除できる。CPU参照の独立性を保ったままbackendを差し替えられる。
- 代償: 一部でデータの受け渡し（コピー）が増える可能性がある。hot pathで影響がある場合は #44 で測り、契約を保ったまま最適化する。
- 未決: Relation Storeを自前で持つか、Msieve等の後段の入力形式に寄せるかは #42 の評価後に決める。

## 実装済みモジュール構成（Bazel 境界）

Issue #31 の実装として、`src/main.cpp` の責務をヘッダ単位および Bazel `cc_library` ターゲット単位で分離し、依存の向きをビルド時に強制している。

| ADR-0001 責務 | 主なファイル | Bazel ターゲット |
|---|---|---|
| Planner | `src/planner.hpp` | `:planner` |
| Mathematical Core | `src/math_core.hpp`, `src/core.hpp`, `src/cofactor128.hpp`, `src/limbs.hpp` | `:math_core`, `:core` |
| Execution Runtime | `src/main.cpp`, `src/tile_reorder.hpp`, `src/verify_pool.hpp` | `:gnfs_native` / `:gnfs_cpu` |
| Algorithm Backend | `src/gpu.cpp`, `src/device_source.hpp`, `src/memory_pool.hpp`, `cpu_wide` | `:gpu_kernels` |
| Verification | `src/verification.hpp`, `src/verify_helpers.hpp` | `:verification`, `:verify_helpers` |
| Relation Store | `src/journal.hpp`, `src/shard_writer.hpp`, `src/fb_cache.hpp` | `:relation_store` |

```mermaid
flowchart LR
    P["Planner (:planner / src/planner.hpp)"]
    ER["Execution Runtime (:gnfs_native, :gnfs_cpu / src/main.cpp)"]
    AB["Algorithm Backend (:gpu_kernels / src/gpu.cpp)"]
    MC["Mathematical Core (:math_core, :core / src/math_core.hpp)"]
    VF["Verification (:verification / src/verification.hpp)"]
    RS["Relation Store (:relation_store / src/journal.hpp)"]

    P --> MC
    ER --> P
    ER --> AB
    ER --> VF
    ER --> RS
    AB --> MC
    VF --> MC
    RS --> VF
```

各モジュールの単体テストは `tests/modules_unit.cpp`（`//:modules_unit`）で独立に検証する。
