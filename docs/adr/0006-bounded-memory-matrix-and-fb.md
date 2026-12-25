# ADR-0006: 単一GPU VRAM超過時の Bounded-Memory GF(2) 行列・Factor-Base 経路（#36 / ARCH-13）

- 状態: **実装済み（Bazel `:bounded_matrix` / `//:bounded_matrix_unit`）**
- 作成日: 2026-12-25
- 関連: #36 (ARCH-13), #26 (ADR-0003), #32 / #42 (ADR-0002), #37 (ADR-0004), #44

## 背景と基本方針

ADR-0004（#37）の実測監査で示した通り、RSA-110〜RSA-129 規模では単一 GPU（24 GiB VRAM）に十分な余裕がある。一方、M2 以降のより大規模な GNFS 問題（数千万行規模の縮約 GF(2) 行列や数百万〜数千万エントリの Factor-Base）で単一 GPU の VRAM 容量不足が実測された場合に備え、**マルチ GPU へ自動的に移行せず**単一ノード内で容量・帯域・正当性を厳密制御できる bounded-memory 経路を `src/bounded_matrix.hpp` として整備する。

本設計は以下の 5 原則を厳守する。

1. **圧縮 + In-Core 最優先**: まず無損失デルタ可変長圧縮（`CompactGF2Matrix`）により単一 GPU VRAM へのインコア格納を優先する。
2. **帯域下限に基づく Out-of-Core vs CPU RAM 常駐比較**: VRAM に収まらない場合は、ホスト RAM 保持 + double-buffered pinned staging によるチャンク SpMV（`OutOfCoreDoubleBuffered`）と CPU RAM 常駐 SpMV（`CpuRamResident`）を、反復ごとの転送量と PCIe / CPU 実効帯域から算出した理論下限時間で比較して選択する（`#44` のベンチマーク比較用に同一行列での強制ルート指定 `force_route` も提供）。
3. **外部記憶は容量確保の Fallback**: 行列がホスト RAM すら超える場合のみ、ADR-0003 の版管理付き `GF2SparseMatrix` バイナリ形式（`GNFSGF2M` v1 + FNV-1a チェックサム）を用いた有界 RAM ストリーミング（`ExternalStorageFallback`）へ退避する。
4. **作業ベクトル超過・予算超過・#42 制約の早期診断と Silent Truncation 禁止**: 作業ベクトル（`x`, `y`, Block Lanczos / Block Wiedemann スクラッチベクトル）が VRAM またはホスト RAM に収まらない場合、単一行がチャンク予算を超える場合、64-bit 列インデックスが設定ビット幅を超える場合、またはストリームが破損している場合は、静かな切り詰めを行わず即座に診断エラーを返す。
5. **自動マルチ GPU 移行の禁止**: すべての `SpMVRoutePlan` は `multi_gpu_allowed = false` を固定し、マルチ GPU 行列分割は ADR-0004 の Gate B に従って別判断とする。

## 4 階層ルート選択アーキテクチャ

```mermaid
flowchart TD
    IN["MatrixGeometry + MemoryBudgets\n(vram, host_ram, disk, PCIe/CPU/GPU/Disk GB/s)"]
    VAL{"幾何・帯域・オーバーフロー検査\nおよび作業ベクトル容量計算"}
    VEC_HOST{"作業ベクトル >\n利用可能 Host RAM?"}
    VEC_VRAM{"作業ベクトル >\n利用可能 VRAM?"}
    T1{"compressed + work_vec\n<= 利用可能 VRAM?"}
    T2{"OOC Double-Buffered vs\nCPU RAM-Resident\n(帯域下限比較)"}
    T3{"Host RAM 超過:\nExternal Chunk <= Disk予算?"}

    R1["Tier 1: InCoreCompressed\n(VRAM常駐・反復転送 0 B)"]
    R2A["Tier 2a: OutOfCoreDoubleBuffered\n(Host保持・VRAM 2-slot pinned staging)"]
    R2B["Tier 2b: CpuRamResident\n(Host RAM常駐圧縮SpMV)"]
    R3["Tier 3: ExternalStorageFallback\n(GNFSXMAT + GNFSGF2M v1 逐次読込)"]
    RU["Tier 4: Unsupported\n(早期診断・silent truncation禁止\nmulti_gpu_allowed = false)"]

    IN --> VAL
    VAL -- "不正/overflow" --> RU
    VAL -- "OK" --> VEC_HOST
    VEC_HOST -- "Yes" --> RU
    VEC_HOST -- "No" --> VEC_VRAM
    VEC_VRAM -- "Yes (GPU不可)" --> T2
    VEC_VRAM -- "No" --> T1
    T1 -- "Yes" --> R1
    T1 -- "No" --> T2
    T2 -- "OOC可 & PCIe LB < CPU LB" --> R2A
    T2 -- "CPU可 & CPU LB <= PCIe LB\n(または Vec > VRAM)" --> R2B
    T2 -- "双方Host不足" --> T3
    T3 -- "Yes" --> R3
    T3 -- "No" --> RU
```

### 帯域下限モデル（反復あたり理論下限時間）

実効帯域は SI 単位（$1\text{ GB/s} = 10^9\text{ B/s}$）で統一し、各経路の 1 反復あたり下限時間（ms）を次式で計算する。

- **In-Core GPU (`InCoreCompressed`)**:
  - 初期ロード後の反復あたり PCIe 転送量は `0 B`。
  - `gpu_incore_lower_bound_ms = (compressed_bytes + input_vec_bytes + output_vec_bytes) / (gpu_bandwidth_gbps * 1e6)`
- **Out-of-Core Double-Buffered (`OutOfCoreDoubleBuffered`)**:
  - 利用可能 VRAM から作業ベクトルを引いた残余を 2 分割し、2 本の staging スロット（`buf[0]`, `buf[1]`）を交互に H2D 転送・計算オーバーラップさせる。
  - チャンク数 `C = ceil(compressed_bytes / staging_chunk_bytes)`、チャンクあたり出力ベクトル片 `chunk_output_bytes = ceil(output_vec_bytes / C)`。
  - 反復転送量: `transfer_bytes_per_iter = compressed_bytes + 2 * chunk_output_bytes`
  - `pcie_lower_bound_ms = transfer_bytes_per_iter / (pcie_bandwidth_gbps * 1e6)`
  - `ooc_iter_lower_bound_ms = max(pcie_lower_bound_ms, gpu_incore_lower_bound_ms)`
- **CPU RAM 常駐 (`CpuRamResident`)**:
  - `cpu_lower_bound_ms = compressed_bytes / (cpu_bandwidth_gbps * 1e6)`
  - ホスト RAM に収まる場合、`ooc_iter_lower_bound_ms < cpu_lower_bound_ms` なら `OutOfCoreDoubleBuffered`、そうでなければ `CpuRamResident` を自動選択する。
- **外部記憶ストリーミング (`ExternalStorageFallback`)**:
  - `disk_lower_bound_ms = external_disk_bytes / (disk_bandwidth_gbps * 1e6)`

## 圧縮表現と作業ベクトル超過処理

### 1. 無損失デルタ可変長表現（`CompactGF2Matrix` / `VarintGF2RowBlock`）

- `GF2SparseMatrix`（`src/stage_contracts.hpp`）の 64-bit CSR から構築し、各行の厳密昇順列インデックス $c_0 < c_1 < \dots < c_{k-1}$ を `[deg, c_0, c_1 - c_0 - 1, ...]` の符号なし LEB128 varint（1〜10 バイト）として格納する。
- 64 行ごとに 64-bit バイトオフセットのチェックポイント（`block_byte_offsets`、約 0.125 B/行）を保持し、任意の行のランダム復号・マルチスレッド分割・予算上限チャンク分割（`split_to_budget`）を高速に行う。
- **完全 64-bit 無損失**: `2^32` を超える列インデックスも切り詰めなしで圧縮・復号できる。一方、`max_index_bits < 64`（例: 32-bit 検証）を指定した場合に範囲外の列または `num_cols` が現れると、静かに切り詰めず `std::overflow_error` を送出する。

### 2. 作業ベクトルメモリモデル（`WorkingVectorFootprint`）と超過ポリシー

Block Lanczos / Block Wiedemann（ブロック幅 `W`、例: `W = 64` → 1 要素 8 B）の作業ベクトル総容量を、オーバーフロー検査付きで明示計算する。

- `input_vector_bytes = ncols * ceil(W / 64) * 8`
- `output_vector_bytes = nrows * ceil(W / 64) * 8`
- `scratch_vectors_bytes = (num_work_vectors - 2) * max(nrows, ncols) * ceil(W / 64) * 8`
- `total_bytes = input_vector_bytes + output_vector_bytes + scratch_vectors_bytes`

超過時の振る舞いは以下の通り明示する。

1. **`work_vectors_exceed_vram == true` かつ `work_vectors_exceed_host_ram == false`**:
   - GPU インコアおよび単純な GPU チャンク SpMV（`x`/`y` VRAM 常駐前提）はいずれも実行不能と判定し、`incore_feasible = false`, `ooc_feasible = false` とする。
   - 行列＋作業ベクトルがホスト RAM に収まれば `CpuRamResident`、収まらずディスク予算が足りれば `ExternalStorageFallback` へ安全にフォールバックする。
2. **`work_vectors_exceed_host_ram == true`**:
   - 単一ホストの標準 SpMV では作業ベクトル自体が収まらないため、`RouteKind::Unsupported`（`RouteDiagnosticCode::WorkVectorsExceedHostRam`）を早期診断として返し、ベクトルタイリング／外部ベクトル LA が必要であることを明示する。

## 外部記憶チャンク形式（`GNFSXMAT` + `GNFSGF2M` v1）

`ExternalStorageFallback` は、有界ホスト RAM バッファのみで全行を走査できるよう以下の 2 層チェックサム付きバイナリ形式を用いる。

- **コンテナヘッダ（56 B, Little-Endian）**: `magic[8] = "GNFSXMAT"` + `version(u32=1)` + `flags(u32=0)` + `num_rows(u64)` + `num_cols(u64)` + `nnz(u64)` + `num_chunks(u64)` + `header_fnv1a(u64)`
- **各チャンク**:
  - チャンク接頭辞（32 B）: `row_begin(u64)` + `chunk_rows(u64)` + `chunk_nnz(u64)` + `chunk_hdr_fnv1a(u64)`
  - チャンク本体: ADR-0003 の標準 `GF2SparseMatrix::serialize()` 出力（`GNFSGF2M` v1 ヘッダ + CSR64 ペイロード + FNV-1a 64-bit トレイラ）
- 読込側（`spmv_external_storage_streaming_from_stream`）は 1 チャンクのみを `GF2SparseMatrix::deserialize()` で復元・検査・SpMV 実行し、直ちに `chunk.release()` / `assert_released()` で解放してから次チャンクへ進む。ヘッダ・接頭辞・ペイロードの 1 ビット改ざんや途中切断はすべて `std::runtime_error` で拒否する。

## Bounded-Memory Factor-Base 分割（`FactorBasePartitioner`）

ふるい工程の Factor-Base（`std::vector<FBRoot>`、16 B/エントリ、`p, mod` 昇順）に対しても VRAM 予算上限に応じた分割・再利用計画を提供する。

- **VRAM 内収容時**: 1 パーティション（`in_core_resident = true`）、初回アップロード後はタイル間再転送 `0 B`（`transfer_bytes_per_tile = 0`）。
- **VRAM 超過時**: 素数・法帯域（`(p, mod)`）境界を尊重して互いに素な連続スライスに分割し、各パーティションの `byte_size <= vram_fb_budget_bytes` を保証する。バッチ再利用数 `tile_reuse_batch` に応じて 1 タイルあたり実効転送量 `ceil(total_bytes / tile_reuse_batch)` を計上する。
- **完全性・非重複検査**: `verify_fb_partition_complete(orig, partitions, budget)` が欠落 0・重複 0・全フィールド一致・予算遵守を検証する。
- **早期診断**: 予算が 1 エントリ（`sizeof(FBRoot)` = 16 B）未満、または未ソート入力の場合は即座に `std::invalid_argument` で拒否する。

## `#42`（Msieve 制約）診断の統合

ADR-0002 / `#42` で整理された Msieve 側の上限を、`MsieveCompatDiagnostics` として `SpMVRoutePlan` と `SpmvExecutionReport` に自動記録する。

| フラグ | 判定条件（ADR-0002 / #42） | ネイティブ 64-bit 経路への影響 |
|---|---|---|
| `exceeds_msieve_uint32_id` | `nrows > 2^32 - 1` または `ncols > 2^32 - 1` または `max_relation_id > 2^32 - 2` | ブロックしない（完全 64-bit 処理継続、`msieve_compatible = false` を明示） |
| `exceeds_msieve_line_limit` | `max_relation_line_bytes > 8191` | 同上（Msieve wrapper 拒否リスクを早期通知） |
| `exceeds_msieve_coord_hash_bits` | `max_coord_a_bits > 37` または `max_coord_b_bits > 27` | 同上（Msieve filter 37/27-bit 誤重複リスクを通知） |
| `exceeds_msieve_prime_limit` | `max_prime_factor_bits >= 48` | 同上 |

## 24 GiB / 96 GiB 予算エンベロープ比較

予約率 5%（24 GiB → 利用可能 22.8 GiB、96 GiB → 利用可能 91.2 GiB）、ブロック幅 `W = 64` における代表的行列規模の計画結果を示す。

| 行列規模（`nrows × ncols`, `nnz`） | 圧縮容量目安 | 作業ベクトル | 24 GiB VRAM / 64 GiB RAM（PCIe 24 vs CPU 80 GB/s） | 24 GiB VRAM / 64 GiB RAM（PCIe 56 vs CPU 32 GB/s） | 96 GiB VRAM / 64 GiB RAM |
|---|---:|---:|---|---|---|
| M2 中規模（`5M × 5M`, `500M`） | 2.5 GiB | 0.22 GiB（6 本） | `InCoreCompressed` | `InCoreCompressed` | `InCoreCompressed` |
| M2 大規模（`30M × 30M`, `4.5B`） | 22.0 GiB | 1.79 GiB（8 本） | `CpuRamResident`（CPU LB < PCIe LB） | `OutOfCoreDoubleBuffered`（PCIe LB < CPU LB） | `InCoreCompressed`（転送 0 B） |
| Host 超過（`100M × 100M`, `25B`） | 90.0 GiB | 2.98 GiB（4 本） | `ExternalStorageFallback`（1 TiB Disk） | `ExternalStorageFallback`（1 TiB Disk） | `ExternalStorageFallback`（64 GiB RAM 制約時） |
| Vec > VRAM（`400M × 400M`, `40B`） | 120.0 GiB | 23.84 GiB（8 本） | `CpuRamResident`（256 GiB RAM 時、`work_vectors_exceed_vram=true`） | `CpuRamResident`（GPU 不可） | `OutOfCoreDoubleBuffered` / `CpuRamResident`（256 GiB RAM 時） |
| Vec > Host（`2B × 2B`, `100B`） | 300.0 GiB | 119.2 GiB（8 本） | `Unsupported`（`WorkVectorsExceedHostRam`） | `Unsupported`（`WorkVectorsExceedHostRam`） | `Unsupported`（96 GiB RAM 時） |

## 検証計画（`//:bounded_matrix_unit`）

`tests/bounded_matrix_unit.cpp` にて以下を継続検証する。

1. **4 経路ビット完全一致・核ベクトル検証**: 4,096 × 4,096（dense 行 + sparse 行 + 空行 + 既知非零核ベクトル `A * v == 0`）に対し、`InCoreCompressed`・`OutOfCoreDoubleBuffered`・`CpuRamResident`（1 / 4 スレッド）・`ExternalStorageFallback` の出力 `BlockVector64` が全 64 レーンでビット一致し、`GF2SparseMatrix::matvec_gf2` と完全一致すること。
2. **24 / 96 GiB 計画エンベロープと縮小実予算ベンチマーク**: 上表の 24 / 96 GiB 計画に加え、約 2 MB 圧縮実行列（16,384 × 16,384, ~1.3M nnz）で `16 MiB` / `1.5 MiB` / `768 KiB` / `512 KiB` VRAM および `1 MiB` Host RAM の各予算下でのピーク使用量・転送量・PCIe 下限時間・wall time・ビット一致を検証する。
3. **64-bit 無損失・早期診断・破損拒否**: `> 2^32` 列インデックスの無損失往復と 32-bit 幅での切り詰め拒否、`GNFSXMAT` / `GNFSGF2M` 改ざん・途中切断の拒否、単一行予算超過・作業ベクトル超過・`#42` 制約フラグの検出、および `FactorBasePartitioner` の完全性・非重複・改ざん検出・極小予算拒否を検証する。
