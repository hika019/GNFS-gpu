# ADR-0004: マルチGPU拡張境界と実測に基づく実装判断ゲート（#37）

- 状態: **承認済み（単一GPU優先。複数GPU実装は M2 単一GPU実測およびオーナー判断まで保留）**
- 作成日: 2026-12-25
- 対象ベースライン: `master`（`f79e68c`）
- 関連: #37 #31 #32 #36 #38 #41 #42 #44、ADR-0001、ADR-0002

## 背景と本 ADR の完了範囲

ADR-0001 では Execution Runtime がグローバルな「GPU 0」を暗黙に前提としない将来境界（#37）を定めた一方、単一GPU の hot path に分散のための間接層やコピーを持ち込まないことを原則とした。

Issue #37 の受入条件に従い、**現時点の完了条件は本設計 ADR、境界契約ヘッダ（`src/device_boundary.hpp`）、および単一GPU回帰・不変条件テスト（`tests/device_boundary_unit.cpp`）のみ**とする。複数GPU実装そのものは本 Issue の対象外であり、M2 の単一GPU実測とオーナーの明示的な意思決定を経て別 Issue 化するまで着手しない。

## 1. 現行単一GPUコードベースのプロセスグローバル状態監査（`f79e68c`）

`src/gpu.cpp` および `src/driver.hpp` の実コード監査の結果、デバイス固有リソースを保持する**7つのプロセスグローバル singleton** が単一 GPU（`GNFS_GPU_DEVICE`、既定 0）を前提としている。

| # | 現行シンボル | 定義箇所 | 保持しているデバイス固有状態 |
|---|---|---|---|
| 1 | `driver()` | `src/gpu.cpp:76` / `src/driver.hpp:71-229` | `cuInit(0)`、`dev`、Primary CUDA Context (`ctx`)、NVRTC ロード済み `module` と `kernels` キャッシュ、ストリーム別 `timers`・`pinned` ステージングバッファ、`DispatchPolicy` |
| 2 | `pool()` | `src/gpu.cpp:224` / `src/memory_pool.hpp:39-116` | VRAM アロケータ（`BoundedPool<PoolBackend>` または `AsyncDriverPool`／`CUmemoryPool`）および `memory_budget_override`（`src/gpu.cpp:190`） |
| 3 | `ledger()` | `src/gpu.cpp:92`（補助: `sharing_stats()` `:86`、`compaction_stats()` `:91`） | VRAM 割り当て・H2D/D2H 転送量・compaction 統計カウンタ |
| 4 | `resident()` / `resident_mutex()` | `src/gpu.cpp:285-286` | side 0/1 のデバイス常駐 Factor Base バッファ（`Dev<FBRoot>`）および更新時 `cuCtxSynchronize()` 排他制御 |
| 5 | `entry_sharing()` | `src/gpu.cpp:380` | 格子エントリテーブルの `std::weak_ptr<EntryRecord>` 共有キャッシュ（`cuEventRecord` / `cuStreamWaitEvent` は同一デバイス内のストリーム間でのみ有効） |
| 6 | `StreamLease::idle()` / `StreamLease::m()` | `src/gpu.cpp:262`（補助: `thread_local current_stream()` `src/driver.hpp:68`、`stream_holds()` `src/gpu.cpp:260`） | 非ブロッキング CUDA ストリームプールと失敗時保留テーブル |
| 7 | `ecm_schedule()` 内 `cache` | `src/gpu.cpp:621-644` | GPU 常駐 ECM `(B1, B2)` 素数べき・stage-2 素数テーブル（`Dev<U> powers, primes2`） |

補足として、`dispatch_profile`（`src/gpu.cpp:52`）、`fused_mark` 内 `static const V max_threads`（`src/gpu.cpp:463`）、および `gpu_wide_batch` 内 `static std::mutex budget_mutex`（`src/gpu.cpp:1133`）も、将来マルチGPU化する際には per-device `DeviceContext` に束縛する対象となる。

## 2. 所有権マトリクス（Ownership Matrix）

現行単一GPU実装と将来のマルチGPU拡張境界における所有権の対応を以下に明文化する。

| リソース / 概念 | 現行の単一GPU実装（`f79e68c`） | 将来のマルチGPU拡張境界（目標所有権） | 単一GPU hot path への影響 |
|---|---|---|---|
| **CUDA Context** | プロセス単一 `driver().ctx`（`cuDevicePrimaryCtxRetain`、既定 ordinal 0） | Per-device `DeviceContext`（`DeviceContextOwnership::cuda_context_owner`）が 1:1 所有。他デバイスへの受け渡し禁止 | `DeviceContext&` 直接参照のみ。仮想関数・ディスパッチ追加なし |
| **BoundedPool / CUmemoryPool** | プロセス単一 `pool()`（`event` / `async` / `legacy` モード） | Per-device `DeviceContext`（`memory_pool_owner`）が独立所有。クロスデバイス共有を禁止（`can_share_pool_with` で検査） | 既存 `BoundedPool` / `AsyncDriverPool` をそのまま直接呼び出し |
| **StreamLease / Non-blocking Streams** | プロセス単一 `StreamLease::idle()` + `thread_local current_stream()` | Per-device `DeviceContext`（`stream_pool_owner`）が自デバイスのストリームプールを所有。デバイス跨ぎ流用を禁止 | スレッドローカル束縛とイベント同期の現行経路を維持 |
| **Resident FB** | プロセス単一 `resident()[2]` + `resident_mutex()` | Per-device `DeviceContext`（`resident_fb_owner`）ごとに独立常駐コピーを保持（デバイス間 P2P 共有しない） | 単一デバイスでは現行通り 1 コピーのみ保持 |
| **EntrySharing** | プロセス単一 `entry_sharing()`（同一デバイス内イベント同期） | Per-device `DeviceContext`（`entry_sharing_owner`）に閉じる。`cuStreamWaitEvent` をデバイス内に限定 | 現行の弱参照キャッシュと `StreamLease` 保持契約を無変更維持 |
| **NVRTC Module（および ECM キャッシュ）** | プロセス単一 `driver().module`, `driver().kernels`, `ecm_schedule()` 内 `cache` | Per-device `DeviceContext`（`nvrtc_module_owner`, `ecm_schedule_owner`）ごとにロード・キャッシュ（同一 SM 世代なら cubin バイト列のみホスト側で共有可） | 現行の cubin キャッシュ・カーネル検索を無変更維持 |
| **Work Queue** | `src/main.cpp` の `job` → `DispatchPool` → `CompletionQueue` → `TileReorderBuffer` | ホスト側コーディネータが論理 `WorkUnitKey` 列を生成し、`SpecialQPartition` で各ワーカーへ互いに素に配分 | `worker_count == 1` (`SingleGpuTag`) は恒等写像・ゼロコピー |
| **Deterministic Seed** | タイル座標・候補位置由来の決定論シード | `derive_work_seed(job_seed, WorkUnitKey)`（SplitMix64）。物理デバイス番号・ワーカー数・ストリームスロットから完全に独立 | `constexpr noexcept` の純粋関数、同期・確保なし |
| **Logical Work ID** | `src/main.cpp` の単調増加タイル番号 `k` および `(q, root, rowidx)` | `WorkUnitKey { logical_work_id, special_q, root, row_index }`（物理デバイス情報を含まない） | 32 byte trivially copyable 値型、追加コピーなし |
| **Durable Relation Store** | `AsyncShardWriter`（`raw-v2` 既定、一時ファイル→原子的 `rename`、`tile-<k>.rels`） | ワーカーは各 `logical_work_id` ごとに `DurableCommitEnvelope`（`exact_dedup_required = true` 必須）として原子的に公開し、下流で厳密 `(a, b)` 重複除去（#41） | 単一GPUでは現行 `ShardWriter` と同一の `raw-v2` 形式・順序で出力 |

### 境界アーキテクチャ図（単一GPU hot path vs 将来の独立 special-q worker）

```mermaid
flowchart LR
    subgraph HostPlan["Host Planner & Logical Work Source"]
        PL["Planner (src/planner.hpp)"]
        WK["Logical WorkUnitKey Stream (logical_work_id, q, root, row)"]
        SD["derive_work_seed (SplitMix64, device-independent)"]
        PT["SpecialQPartition (K=1 zero-copy identity / K>1 disjoint)"]
        PL --> WK
        WK --> SD
        WK --> PT
    end

    subgraph SinglePath["Current Single-GPU Hot Path (K=1, SingleGpuTag)"]
        DC0["DeviceContext 0 (Driver, Pool, Streams, Resident FB, EntrySharing, NVRTC, ECM)"]
        VF0["CPU Verification (src/verification.hpp)"]
        DC0 --> VF0
    end

    subgraph FuturePath["Future Gate A Only: Independent special-q Workers (K>1, No Inter-GPU Sync)"]
        DC1["DeviceContext 1 (Independent CUDA Ctx / Pool / FB)"]
        DCK["DeviceContext K-1 (Independent CUDA Ctx / Pool / FB)"]
        VFK["Independent CPU Verification"]
        DC1 --> VFK
        DCK --> VFK
    end

    subgraph DurableStore["Durable Relation Store (#41 Exact Dedup Contract)"]
        ENV["DurableCommitEnvelope (exact_dedup_required=true, atomic tile-<id>.rels)"]
        DEDUP["Canonical Exact (a, b) Dedup & Merge (raw-v2)"]
        POST["Postprocessing (Msieve / CADO Filter, LA, Sqrt)"]
        ENV --> DEDUP
        DEDUP --> POST
    end

    PT -- "K=1 direct (zero indirection)" --> DC0
    PT -. "Gate A only (future issue)" .-> DC1
    PT -. "Gate A only (future issue)" .-> DCK
    VF0 --> ENV
    VFK -. "No MPI / NCCL / P2P" .-> ENV
```

## 3. ゼロオーバーヘッド契約（`src/device_boundary.hpp`）

`src/device_boundary.hpp` は単一GPU の hot path に一切の実行時コストを持ち込まないヘッダオンリー契約として実装する。

1. **仮想ディスパッチ・同期プリミティブの排除**:
   - 全契約型（`DeviceId`, `SingleGpuTag`, `WorkUnitKey`, `DeviceContextOwnership`, `SpecialQPartition`, `CanonicalRelation`, `DurableCommitEnvelope`）に対して `static_assert(!std::is_polymorphic_v<...>)` を強制し、vtable を禁止する。
   - `<mutex>`, `<thread>`, `<atomic>`, CUDA/MPI/NCCL ヘッダに一切依存しない。
2. **所有権とデバイス親和性の明示**:
   - `DeviceContextOwnership` はコピー禁止（`!std::is_copy_constructible_v`）かつムーブ可能とし、1 デバイスに属する 7 資源の親和性を `validate_affinity()` / `require_pool_affinity()` / `require_stream_affinity()` で検証する。クロスデバイスのプール・ストリーム共有は契約上禁止する。
3. **決定論的シードと #41 契約の必須化**:
   - `derive_work_seed(job_seed, key)` は `WorkUnitKey` のみに依存し、物理 `DeviceId`・ワーカー数・ストリームスロットに対する不変性を型レベルと単体テストで保証する。
   - `DurableCommitEnvelope` は `exact_dedup_required = true` を強制し、`GNFS_GEOMETRIC_DEDUP=1` のような順序依存・推測による relation 破棄を複数ワーカー出力へ混入させない。任意のワーカー分割・完了順序で合流しても、正規化 `(a, b)`（`b > 0`, `gcd(|a|, b) == 1`）の厳密重複除去集合が完全一致することを `merge_canonical_relations()` で検証可能にした。

## 4. 単一GPU実測に基づく判断ゲート（Empirical Decision Gate）

現 `master` における RTX 4090（24 GiB VRAM） / Windows 11 WDDM / CUDA 13.4 上の実測データは以下の通りである。

### 4.1 RSA-110 完全素因数分解（`9902870`）工程別内訳

合計所要時間: **19m 07s（1,147.0 s）**、ピーク GPU reserved VRAM: **約 238 MB / 24 GiB（1.0%）**。

| 工程 | 実測時間 (s) | 全体比 (%) | 実行資源 | 備考 |
|---|---:|---:|---|---|
| `polyselect` | 73.8 | 6.4% | CPU | 多項式選択 |
| `collection` | 615.6 | 53.7% | 単一 GPU + CPU 検証 | ふるい・補因子・検証・シャード出力 |
| `dedup` | 220.2 | 19.2% | CPU / Disk | `#41` 厳密 `(a, b)` 重複除去 |
| `import` | 10.6 | 0.9% | CPU / SQLite | 取り込み |
| `filter` | 140.6 | 12.3% | CPU (Msieve) | 行列縮約 |
| `LA` | 46.6 | 4.1% | CPU (Msieve) | GF(2) Block Lanczos |
| `sqrt` | 28.9 | 2.5% | CPU (Msieve) | 平方根・因数抽出 |
| **合計** | **1,147.0** | **100.0%** | — | **ピーク GPU VRAM ≈ 238 MB** |

### 4.2 RSA-129 20タイル・6ストリーム収集の VRAM 実測

| プールモード | ピーク reserved VRAM | 24 GiB に対する占有率 |
|---|---:|---:|
| `event`（既定） | 2,828 MB | 11.5% |
| `async`（`CUmemoryPool`） | 1,600 MB | 6.5% |

### 4.3 実測からの判断

1. **容量律速ではない**: RSA-110 で 1.0%、RSA-129（6 ストリーム同時実行）でも 6.5〜11.5% であり、単一 GPU の VRAM に十分な余裕がある。
2. **LA 律速ではない**: RSA-110 で `LA` は 46.6 s（4.1%）にとどまり、むしろ `dedup`（19.2%）や `filter`（12.3%）など CPU/I/O 後段の比重が大きい。
3. **MPI / NCCL / P2P の非依存決定**: 現段階で通信ライブラリ（MPI / NCCL）や GPU 間 P2P（NVLink / PCIe peer-to-peer）を必須依存に加える根拠はない。ビルド複雑性・Windows WDDM 互換性・保守コストを悪化させるため、**MPI / NCCL / P2P は必須依存から明確に除外する**。

## 5. 将来の 2 つの独立した意思決定ゲート

将来の複数GPU実装は、単一GPU最適化完了後の M2 実測データとオーナー承認に基づき、以下の **2 つの独立したゲート** で別々に判断し、採用する場合は個別の Issue を起票する。

### Gate A: 独立 special-q worker の追加（第1候補）

行列分割より先に検討する唯一の第一候補。GPU 間の通信・同期を一切必要としない embarrassingly parallel 拡張である。

- **発動条件（すべてを満たすこと）**:
  1. M2 規模（例: c130〜RSA-155 相当）の単一GPU最適化後実測において、`collection` の wall time が E2E 全体の **70% 超**を占め、目標 wall-clock 予算を超過する。
  2. 1 ワーカーあたりの常駐 Factor Base と inflight タイル作業領域が各 GPU の VRAM に収まる。
  3. 複数 GPU の調達・運用費用と、`dedup` / `filter` / シャード I/O 帯域を含めた E2E 短縮効果が見合う。
- **実装方針（Gate A 通過後の別 Issue）**:
  - 第 1 節で監査した 7 つのグローバル singleton を per-device `DeviceContext` に集約する（単一GPUでは `DeviceContext&` を直接渡すのみで hot path 無劣化を維持）。
  - `SpecialQPartition` で互いに素な `WorkUnitKey` を各 worker（プロセス分離またはスレッド分離）へ割り当てる。
  - 各 worker は独立に `tile-<logical_work_id>.rels`（`raw-v2`、`exact_dedup_required = true`）を原子的リネームで出力し、下流の exact `(a, b)` dedup（`#41`）のみで合流する。MPI / NCCL / P2P は不要。

### Gate B: 分散 / マルチGPU GF(2) 行列分割（別ゲート）

Gate A とは完全に切り離された別個の判断ゲートとする。GF(2) Block Lanczos / Block Wiedemann の反復ごとの全通信（all-reduce / ベクトル境界交換）は PCIe・WDDM 環境で強い通信律速になりやすいため、以下の代替策を**すべて実測・比較した後**でなければ着手しない。

- **事前に必須とする単一ノード代替評価**:
  1. 単一GPU インコア圧縮行列（dense/sparse 分離・ビットパック・圧縮インデックス）の上限容量と SpMV 速度。
  2. ホスト RAM からの out-of-core SpMV（`#36`）の PCIe 転送オーバーヘッドと実効反復時間。
  3. CPU Block Lanczos / Block Wiedemann（Msieve / CADO BWC、ADR-0002）のマルチコア性能とメモリ使用量。
- **発動条件**:
  - 上記 3 つの代替策すべてが M2 の容量または wall-clock 予算を満たさず、かつ PCIe / NVLink 通信コスト・実装保守コスト・ハードウェア費用を織り込んでもマルチGPU行列分割が優位であると定量的に証明された場合のみ、オーナー判断のうえ別 Issue として着手する。

## 結果とトレードオフ

- **良い点**:
  - 単一GPUの実行経路・性能・ビルド依存（Windows/Linux CPU CI、NVRTC）に一切のオーバーヘッドや外部通信依存を持ち込まない。
  - `src/device_boundary.hpp` と `tests/device_boundary_unit.cpp` により、将来マルチGPUが必要になった際に破綻しやすい 4 つの不変条件（デバイス所有権分離、シードのデバイス独立性、special-q 分割の完全被覆・非重複、`#41` exact dedup 合流の一致）を今から継続的に検証できる。
- **制約・将来作業**:
  - `src/gpu.cpp` の 7 つの singleton の実際の `DeviceContext` 化は Gate A 通過まで行わない（不要な大規模リファクタリングによる単一GPU回帰リスクを避ける）。
  - M2 単一GPU実測データが揃った時点で、本 ADR の Gate A / Gate B に照らしてオーナー判断を記録する。
