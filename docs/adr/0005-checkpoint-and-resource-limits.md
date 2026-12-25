# ADR-0005: 大規模入力の長時間実行・チェックポイント・資源上限設計（#38 / ARCH-15）

- 状態: **承認済み（契約ヘッダ・Python チェックポイント基盤・単体/E2E 障害再開テスト実装済み）**
- 作成日: 2026-12-25
- 関連: #38 (ARCH-15), #31 (ADR-0001), #32 / #42 (ADR-0002), #26 (ADR-0003), #37 (ADR-0004), #41（厳密 dedup・durable commit 契約）, #44（checkpoint overhead / 再計算上限の継続計測）

## 背景

c130〜RSA-155 規模の GNFS 実行は数時間〜数日に及ぶ長時間ジョブとなる。既存の `AsyncShardWriter`（`src/shard_writer.hpp`）・`ImportInventory`（`tools/finish.py`）・`ExactRelationStore` / `valid_checkpoint`（`tools/msieve.py`）は個別のクラッシュ耐性を備えていたが、パイプライン全体を貫く以下の横断契約が未定義だった。

1. **バージョン付きジョブマニフェストの欠如**: 工程を跨いだ `schema_version`・`job_id`・多項式ハッシュ・設定指紋・決定論的乱数シード・厳密重複排除モード（`dedup_mode = "exact"`）・資源予算・成果物 SHA-256 を一元管理する仕組みが必要だった。
2. **検証済み relation の durable commit と logical work 完了の分離（#41）**: 部分コミット後にプロセスが強制終了された work を「完了」と誤認すると未処理領域が永久欠落する。永続化済み relation の保護と未処理領域の再試行可能性を型・台帳レベルで分離する必要がある。
3. **線形代数（Krylov / Lingen / Mksol / Msieve `-ncr`）の再開契約**: 行列不一致やベクトルファイル破損（bit-flip / 切り詰め）のまま再開すると計算全体が無意味化する。再開前に行列 SHA-256・反復単調性・シード・全ベクトル SHA-256・バイナリフレーミングを検証し、破損時は安全に直近の有効チェックポイントへロールバックする契約が必要だった。
4. **時間・I/O 予算に基づくチェックポイント間隔と資源事前診断**: 固定間隔では大規模チェックポイント時に I/O 律速・高オーバーヘッドを招く一方、無検査起動では実行中盤での OOM / ディスク満杯クラッシュを招く。
5. **電源断耐久性の正確な明記**: 実際には保証できないハードウェア層の永続性を誇張せず、`fsync`・原子的置換・OS/SSD 書き込みキャッシュの限界を正直に文書化する必要がある。

## アーキテクチャ構成

本設計は C++17 ヘッダ契約（`src/checkpoint_manifest.hpp`）と Python 実行・監査・回復ツールキット（`tools/checkpoint.py`）で同一スキーマ（`schema_version = 1`）を共有する。

```mermaid
flowchart TD
    PRE["Pre-flight Diagnostics\n(Host RAM / Disk Free / GPU VRAM)"]
    MAN["Versioned JobManifestStore\n(schema_version=1, atomic fsync+replace,\nmanifest_sha256, work_ledger)"]
    POLY["Stage 1: polyselect\n(poly_sha256, deterministic_seed)"]
    COLL["Stage 2: collection\n(tile-<logical_work_id>.rels raw-v2,\ndurable commit != work complete #41)"]
    DEDUP["Stage 3: dedup-store\n(ExactRelationStore SQLite WAL,\nexact (a,b) dedup)"]
    LA["Stage 4: LA (Krylov / Lingen / Mksol /\nMsieve -ncr)\n(la_checkpoint_manifest.json +\nmatrix_sha256 + vector SHA-256)"]
    SQRT["Stage 5: sqrt\n(job.dat.dep SHA-256,\nproduct-verified factors.json)"]
    REC["Audit & Recovery Scanner\n(orphan .tmp cleanup, corrupt shard quarantine,\nvalid shards untouched)"]

    PRE -- "fail-fast if insufficient" --> MAN
    MAN --> POLY --> COLL --> DEDUP --> LA --> SQRT
    REC -- "on restart / crash" --> COLL
    REC --> MAN
```

## 1. バージョン付きジョブマニフェスト（`schema_version = 1`）

`src/checkpoint_manifest.hpp` の `JobManifest` および `tools/checkpoint.py` の `JobManifestStore` は以下のフィールドを必須とする。

| フィールド | 型 | 役割・再開時の互換規則 |
|---|---|---|
| `schema_version` | `uint32` (`1`) | スキーマ互換チェック。未知バージョンは拒否。 |
| `job_id` | `string` | 論理ジョブ識別子。再開時一致必須。 |
| `n_decimal` | `string` | 対象整数 $N$ の 10 進表現。再開時一致必須。 |
| `poly_sha256` | `string` (64 hex) | 多項式ファイルの SHA-256。再開時一致必須。 |
| `settings_fingerprint` | `string` | `PlanConfig::fingerprint()`（`GNFS029`/`GNFS031`）。再開時一致必須。 |
| `deterministic_seed` | `uint64` | 乱数シード（`WorkUnitKey` 由来シードと連動）。再開時一致必須。 |
| `dedup_mode` | `string` (`"exact"`) | `#41` 厳密 `(a, b)` 重複排除を強制。lossy 発見的モードは拒否。 |
| `vram_budget_bytes` | `uint64` | VRAM 予算。**再開時に変更可能**（`budget_history` に履歴記録）。 |
| `host_ram_budget_bytes` | `uint64` | ホスト RAM 予算。**再開時に変更可能**。 |
| `disk_budget_bytes` | `uint64` | ディスク予算。**再開時に変更可能**。 |
| `checkpoint_interval_seconds` | `double` | チェックポイント間隔。**再開時に変更可能**。 |
| `checkpoint_io_budget_bytes_per_min` | `uint64` | チェックポイント I/O 予算。**再開時に変更可能**。 |
| `durable_fsync_mode` | `string` | 実測の同期方式（`file_fsync_and_atomic_replace` または `file_and_dir_fsync_and_atomic_replace`）。 |
| `manifest_sha256` | `string` (64 hex) | 正規化 JSON ペイロード全体の SHA-256 整合性検証タグ。 |

数学的ジョブ同一性（`job_id`, `n_decimal`, `poly_sha256`, `settings_fingerprint`, `deterministic_seed`, `dedup_mode`）は厳格一致を要求する一方、実行時資源予算（`vram_budget_bytes`, `host_ram_budget_bytes`, `disk_budget_bytes`, `--batch`, チェックポイント間隔）は異なる値での再開を明示的に許可する。

## 2. 工程別チェックポイント契約

| 工程 | 永続成果物 | 論理 Work ID / 進捗キー | 検証条件（再開ゲート） | 失敗・破損時の動作 |
|---|---|---|---|---|
| **polyselect** | `job.poly` | `job_id` | `poly_sha256` 一致、$f(m) \equiv 0 \pmod N$ 検証 | 再選択または明示エラー停止 |
| **collection** | `tile-<k>.rels` (`raw-v2`), `manifest.txt`, `job_manifest.json` | `logical_work_id = tile_id` + `processed_subregions / total_subregions` | ヘッダ・全 relation 構文・`# Total` フッタ・SHA-256 | 孤立 `.tmp` 削除、破損シャードのみ隔離（正常シャードのバイト・`mtime` は無変更）、未完了タイルのみ再計算 |
| **dedup-store** | `imports.sqlite3`, `msieve.sqlite3`（WAL, `synchronous=FULL`） | bundle ID / タイル名 | SQLite トランザクション境界 + 既インポート SHA-256 | 未コミットトランザクション自動ロールバック、未取込バンドルのみ再取込 |
| **filter** | `job.dat`, `job.dat.cyc`, `state.json` | phase = `filter` | `job.dat` プレフィックス SHA-256、`job.dat.cyc` SHA-256 | 不一致時は下流成果物を全無効化し安全に再実行 |
| **Krylov / Lingen / Mksol** | `la_checkpoint_manifest.json` + ベクトルファイル群（`krylov_*.bin`, `mksol_*.bin`） | `(stage, iteration, block_width)` | `matrix_sha256` 一致、反復単調非減少、`random_seed` 一致、全ベクトルファイルのサイズ＋SHA-256 一致 | 1 バイトでも破損・切り詰め・行列不一致があれば再開拒否（`restart_from_last_valid_checkpoint`） |
| **Msieve `-ncr` (Lanczos)** | `la_checkpoint_manifest.json` + `job.dat.chk` + `job.dat.mat` | `stage = "msieve_lanczos"`, `iteration` | 上記 SHA-256 契約に加え VBITS=64 バイナリフレーミング（`bits == 64`, `n == cols`, `0 < dense <= rows <= cols`, `solved <= rows`, `iteration > 0`, `dim <= 64`, 厳密サイズ `16 + 7*64*8 + 64*4 + 4 + 5*n*8`） | 不一致・破損時は `-ncr` を禁止し直近有効チェックポイントまたは行列構築済み状態から安全再開 |
| **sqrt** | `job.dat.dep`, `factors.json` | phase = `sqrt` | `job.dat.dep` SHA-256、因数の厳密積 $\prod f_i = N$ 独立検証 | 失敗依存関係をスキップし次依存を試行、未検証因数は出力禁止 |

## 3. Durable Commit と Logical Work 完了の厳密分離（#41）

`WorkCompletionRecord`（C++）および `JobManifestStore`（Python）は、検証済み relation のディスク永続化と論理 work の完了を明確に 2 段階に分離する。

```mermaid
stateDiagram-v2
    [*] --> PENDING
    PENDING --> COMMITTED_PARTIAL: record_durable_commit()\n(relations_committed, relations_sha256)
    COMMITTED_PARTIAL --> COMMITTED_PARTIAL: additional subregion commit
    COMMITTED_PARTIAL --> COMPLETED: mark_work_completed()\nONLY IF processed_subregions == total_subregions
    PENDING --> FAILED_RETRYABLE: mark_work_failed()
    COMMITTED_PARTIAL --> FAILED_RETRYABLE: mark_work_failed()\n(preserves committed relations_sha256)
    FAILED_RETRYABLE --> COMMITTED_PARTIAL: retry commit
    COMPLETED --> [*]
```

- **不変条件 1**: `record_durable_commit()` は `COMMITTED_PARTIAL` に遷移させ、検証済み relation 数と SHA-256 を記録するが、**`completed_watermark` は決して進めない**。
- **不変条件 2**: `mark_work_completed()` は `processed_subregions == total_subregions` かつ有効な `relations_sha256` が存在しない限り例外送出して拒否する。未処理領域を残したまま完了マークされる経路を構造的に遮断する。
- **不変条件 3**: 失敗・強制終了した work は `FAILED_RETRYABLE` として再試行対象に残る。再試行で重複 relation が生成されても、`dedup_mode = "exact"`（#41）により下流で正規 `(a, b)` 厳密重複排除されるため、最終 relation 集合は強制終了・再試行・予算変更に対してビット一致する。
- **不変条件 4**: `completed_watermark` は $0, 1, \dots, W-1$ がすべて `COMPLETED` である最大の連続接頭辞として算出され、途中に `FAILED_RETRYABLE` や `PENDING` が残る場合は飛び越えない。

## 4. 時間・I/O 予算によるチェックポイント間隔決定式

チェックポイント 1 回の書き出しサイズを $S$（bytes）、許容 I/O 帯域予算を $B_{\mathrm{io}}$（bytes/s）、実効ストレージ書き込み速度を $W$（bytes/s、未指定時は $W = B_{\mathrm{io}}$）、目標チェックポイントオーバーヘッド上限を $r$（既定 $r = 0.02 = 2\%$）、許容最大喪失作業時間（壁時計時間）を $T_{\mathrm{time}}$（s）とする。

$$
t_{\mathrm{write}} = \frac{S}{W}, \qquad
T_{\mathrm{io}} = \frac{S}{B_{\mathrm{io}}}, \qquad
T_{\mathrm{overhead}} = \frac{t_{\mathrm{write}}}{r} = \frac{S}{W \cdot r}
$$

安全下限 $T_{\mathrm{floor}} = \max(T_{\mathrm{io}}, T_{\mathrm{overhead}})$ に対し、実効間隔 $T$ を次式で定める（`CheckpointPolicy::plan` / `CheckpointIntervalPlanner.compute_interval_seconds`）。

$$
T = \begin{cases}
T_{\mathrm{time}} & \text{if } T_{\mathrm{time}} \ge T_{\mathrm{floor}} \quad (\text{time\_budget 律速}) \\
T_{\mathrm{floor}} & \text{if } T_{\mathrm{time}} < T_{\mathrm{floor}} \quad (\text{io\_or\_overhead\_budget 律速})
\end{cases}
$$

- **オーバーヘッド上界**: 常に $t_{\mathrm{write}} / T \le r$（既定 $\le 2\%$）かつ平均チェックポイント帯域 $S / T \le B_{\mathrm{io}}$ を満たす。
- **喪失作業量上界**: 異常終了時に失われる最大作業時間は $T$ 秒以内（collection 段階では原子シャード単位のため最大 `max_lost_work_units` タイル、LA 段階では `max_lost_iterations` 反復以内）。I/O 予算が壁時計目標より厳しい場合は $T_{\mathrm{floor}}$ へ安全クランプし、実質的な最大喪失時間 $T_{\mathrm{floor}}$ を正直に報告する。
- **#44 との連携**: `CheckpointIntervalPlanner.metrics()` は `checkpoint_overhead_pct`・`checkpoint_write_seconds`・`checkpoint_bytes_written`・`peak_disk_bytes` を常時記録し、#44 の計測基盤で回帰監視する。

## 5. 事前資源診断（Pre-flight Diagnostics）

`preflight_resource_check()` はジョブ開始前に以下を実測し、1 項目でも要求予算を下回れば即座に `ResourcePreflightError` で失敗理由・要求量・利用可能量を出力する（実行中盤での静かな OOM / ディスク満杯を防止）。

- **Host RAM**: Windows は `kernel32.GlobalMemoryStatusEx`（`ullTotalPhys`, `ullAvailPhys`）、Linux は `/proc/meminfo`（`MemTotal`, `MemAvailable`、フォールバック `os.sysconf`）。
- **Disk 空き容量**: 対象作業ディレクトリ（未作成時は最寄りの既存親ディレクトリ）の `shutil.disk_usage()`。
- **GPU VRAM**: 明示指定値または `nvidia-smi --query-gpu=memory.total,memory.free`。CPU-only 実行（`vram_budget_bytes == 0`）では GPU 不在でも正常通過する。

## 6. 電源断耐久性の保証範囲と限界（明示契約）

本リポジトリにおけるチェックポイント公開手順（`atomic_write_bytes` / `atomic_write_json`）と電源断耐久性の実態を以下に明記する。

| 層 | 実装している保証 | 実装していない保証 / 既知の限界 |
|---|---|---|
| **アプリケーション / プロセス異常終了（SIGKILL / プロセス強制終了 / OOM Kill）** | 同一ディレクトリの一時ファイル（`.*.tmp`）へ全量書き出し → `flush()` → `os.fsync(fd)` → `close()` → 原子的 `os.replace()`。中断された `.tmp` は再開時に自動削除され、既存の有効ファイルは破壊されない。 | なし（プロセス強制終了に対して原子的切り替えを保証）。 |
| **OS ページキャッシュ / ファイルシステム（POSIX: ext4 / XFS 等）** | `os.fsync(fd)` によりファイルデータをフラッシュし、置換後に親ディレクトリにも `os.fsync(dir_fd)` を実施（`file_and_dir_fsync_and_atomic_replace`）。SQLite は `journal_mode=WAL` + `synchronous=FULL`。 | ファイルシステムが `barrier=0` やディレクトリ fsync 非対応のマウントオプションで運用されている場合、ディレクトリエントリ更新が電源断直前に巻き戻る可能性がある。 |
| **OS ページキャッシュ / ファイルシステム（Windows NTFS）** | `os.fsync(fd)`（Win32 `FlushFileBuffers`）でファイルデータをフラッシュし、`os.replace()`（`MoveFileExW`）で置換（`file_fsync_and_atomic_replace`）。POSIX の親ディレクトリ `fsync` は存在しないため、ディレクトリ更新の整合性は NTFS メタデータジャーナリングに依存する。 | ディレクトリエントリの即時ディスク到達をアプリケーション単独では強制できない。 |
| **ハードウェア / SSD / RAID コントローラ** | OS 経由のフラッシュ要求を発行する。 | 電源保護（PLP）のない民生用 SSD や、FUA / FLUSH CACHE を無視する揮発性ライトバックキャッシュ設定下での瞬間電源断では、フラッシュ済み応答後のデータでも欠損・破損し得る。 |
| **破損検出・回復フォールバック** | 上記ハードウェア起因の破損・切り詰め・bit-flip が発生しても、`manifest_sha256`・`audit_and_recover_relation_dir()`・`validate_la_checkpoint()` が再開時に必ず検出し、破損ファイルのみを隔離して安全に再計算する。静かな破損継続は許容しない。 | 複数シャードが同時に媒体障害で喪失した場合、喪失タイル数分の再計算が必要になる。 |

## 7. 検証計画と受入条件の対応

- **C++17 契約ヘッダ**: `src/checkpoint_manifest.hpp`（`JobManifest`, `WorkCompletionRecord`, `KrylovMksolCheckpointContract`, `CheckpointPolicy`, `Sha256`, `fnv1a_64`）。
- **単体テスト（`tests/checkpoint_unit.py` / `//:checkpoint_unit`）**:
  - 事前診断（正常通過、RAM/VRAM/ディスク不足の早期失敗、実 OS 検出）。
  - バージョン付きマニフェストの原子的公開、破損・改ざん・切り詰め・同一性不一致の拒否、異なる予算での再開、孤立 `.tmp` 掃除。
  - `#41` durable commit と work 完了の分離（部分コミット完了拒否、失敗時コミット保持＋再試行、ギャップ非飛び越し watermark）。
  - 時間予算 vs I/O 予算のチェックポイント間隔計算とオーバーヘッド・ピークディスク計測。
  - Krylov / Mksol / Msieve `-ncr` チェックポイントの正常検証および bit-flip・切り詰め・行列変更・シード不一致の拒否。
  - シャード監査・回復（切り詰め・bit-flip・構文破損・孤立 `.tmp` の回復、正常シャードのバイト＆`mtime` 無変更）。
- **E2E 障害・破損・予算変更再開テスト（`tests/checkpoint_e2e.py` / `//:checkpoint_e2e`）**:
  - 実 `gnfs_cpu` 実行での 6 タイル基準実行 → 途中停止＋孤立 `.tmp`＋タイル 2 切り詰め破損注入 → 監査・回復（タイル 0..1 の SHA-256 および `mtime` 完全維持、喪失作業量 $\le 1$ タイル）→ 異なるメモリ/バッチ予算での再開 → 基準実行と正規化 relation SHA-256 100% 一致を検証し、`checkpoint_overhead_pct`・`max_lost_work_tiles`・`peak_disk_bytes`・`peak_rss_bytes` を実測出力する。
