# ADR-0002: Msieve後段の採用範囲と比較ゲート（#32・#42・#33・#35・#29）

- 状態: **確定（Accepted — M1・c130 既定後段として採用、CADO/Cognition は任意比較参照）**
- 日付: 2026-12-26 JST（初回暫定版: 2026-12-02 JST）
- 関連: #42 #32 #33 #35 #29 #34 #44（#43 ライセンスは所有者判断により引き続き保留）

## 決定

公式 SourceForge SVN `trunk@r1136`（`third_party/msieve/r1136.manifest` 114 ファイル SHA-256 固定、ビルド時取得・ソース非同梱）＋最小パッチ（`third_party/msieve/portability.patch`）を、**Windows/Linux 共通・Docker/WSL 不要の Bazel ネイティブ既定後段（filter `-nc1` / LA `-nc2`,`-ncr` / sqrt `-nc3`）として正式採用**する。

- **CADO-NFS / Cognition** は Docker ベースの比較参照・任意経路として維持し、本番必須依存から廃止する（#32）。
- **既存ネイティブ Gauss 消去**（`src/filter.hpp`）および `tools/la_backend.py:NativeGaussOracle` は小規模独立オラクルとして維持する（#29）。
- **自前単一 GPU GF(2) LA（#34）** は c130 実測で LA 比率が **11.62%**（20% ゲート未満）・Msieve LA ピーク RSS が **458.9 MB** に収まったため見送りとし、詳細は [ADR-0007](0007-gpu-la-go-no-go.md) に固定する。

## c130 フル完走・同一行列比較結果（2026-12-26 JST）

- 入力: 固定 seed 130 桁半素数 `validation/arch-through3/c130.poly`（非モニック 5 次、`c5=7560, Y1=1665957949173400063`）
- 関係式集合: raw **38,728,355** / 一意 **20,198,567** / 重複 **18,529,788**（canonical SHA-256 `7b5379d3bbb7029d...`）
- バイナリ / イメージ: Msieve r1136+patch（SHA-256 `bdb127ad167bdbe6...`）、CADO `692ecb7e62f0`、Cognition `f01239498015`、16 スレッド、Windows 11 / RTX 4090
- 検証済み因数積: `72534732491737853830050416469636886347858876021791201305812952577 × 78214124846612144770724876070570519548401039939509385248782516743 == N`
- 詳細証跡: `validation/arch-through3/c130-comparison-full.json`、`validation/arch-through3/c130-la-resume.json`

### 同一 20,198,567 unique 関係式による全後段比較

| 工程 / 指標 | Msieve（ネイティブ・Docker 不要） | CADO-NFS（Docker CPU 16T） |
|---|---:|---:|
| filter 時間 / Peak RSS | **256.4 s** / **729.0 MB** | 198.1 s（makefb..replay 計） / — |
| filter 後行列 | `940,687 × 940,914`, nnz `87,746,191`（fill-in 比 0.817） | `868,928 × 868,736`, sparse nnz `96.93M` + dense `10.91M` |
| LA 時間 / Peak RSS | **573.1 s** / **458.9 MB** | 1,380.5 s（bwc 計） / — |
| sqrt 時間 / Peak RSS | **164.2 s** / **242.0 MB** | 64.9 s（chars + sqrt） / — |
| 後段合計 Wall / 全体 Peak RSS | **1,040.1 s**（実工程 993.7 s） / **729.0 MB** | 1,702.9 s / **1,931.7 MB** |
| 厳密 dedup 後 Msieve 側追加重複 | **0 件**（128-bit 座標キー修正済み） | 0 件 |
| 因数積 = N | **PASS** | **PASS** |

### 同一縮約行列（`940,735 × 940,914`, nnz `107,356,465`, SHA-256 `7a8380479824bf0c...`）3 方式比較

| LA バックエンド | Wall 中央値 `[min, max]` | Peak Host RSS | 独立 `Av=0` / Rank | 同一 cycle map で sqrt 積 = N |
|---|---:|---:|:---:|:---:|
| **Msieve Block Lanczos (`-nc2`, 16T, n=3)** | **518.3 s** `[517.8, 522.6]` | **432.6 MB** `[432.5, 433.4]` | `true` / **30** | **PASS** |
| **CADO BWC (Docker CPU 16T, n=3)** | **1,237.0 s** `[1,236.6, 1,241.3]` | **1,422.8 MB** `[1,402.7, 1,437.6]` | `true` / **64** | **PASS**（492.4 s） |
| **Cognition BWC (Docker RTX 4090 GPU, n=1)** | **151.2 s** | **1,373.4 MB** | `true` / **64** | **PASS**（328.3 s） |

### 実大規模 LA 中断・`-ncr` 再開検証（`c130-la-resume.json`）

- c130 実縮約行列（`940,735 × 940,914`）の Block Lanczos を `iter = 3,164, dim = 200,059`（約 21.3%、113.0 s）で中断し、`job.dat.chk`（37,640,420 bytes = 35.9 MiB）を生成。
- `tools/checkpoint.py` でバイナリフレーミングと `la_checkpoint_manifest.json`（行列 SHA-256 照合含む）を検証後、`-ncr` で再開。
- 正確に `iter = 3,164 (dim = 200,059)` から再開（ロスト反復 **0**）、残余 407.0 s で全 14,880 反復を完走（合計 **520.0 s**、非中断中央値 518.3 s に対し **+0.33%**）。
- 独立 `Av = 0`（`rank = 30, syndrome_zero = true`）および `-nc3` 平方根（164.0 s）で `prod(factors) == N` を検証完了。

## 実施した最小パッチと残る M2 拡張制約

`third_party/msieve/portability.patch` にて以下 3 点を最小修正し、CPU CI（`//:msieve_coordinate_filter`, `//:la_backend_unit`, `//:msieve_gmp_unit`, `//:msieve_smoke`, `//:msieve_e2e`）で Windows / Linux 双方の回帰を固定した：

1. **128-bit 完全 `(a, b)` 重複キー化（#33）**: `gnfs/filter/duplicate.c` の pass 1 / pass 2 を従来の 37/27-bit 切詰めから 4-word（128-bit）完全キーへ拡張し、大座標（`|a| >= 2^37`, `b >= 2^27`, `b >= 2^32`）での誤重複破棄を解消。
2. **`b >= 2^63` 互いに素判定の符号付きオーバーフロー修正（#33）**: `gnfs/relation.c` を符号なし剰余 `abs_a % b` へ修正。
3. **100 万行以下行列での LA チェックポイント有効化（#35・#42）**: `common/lanczos/lanczos.c` の既定閾値を `max_nrows > 10000` へ下げ、`chk_interval` / `chk_stop_after` による決定論的チェックポイント出力と `-ncr` 再開を可能化。

### M2 への明示的制約
- 入力 1024-bit 以下、多項式次数 3〜8、素因子 `< 2^48`（`lpb 33..44` 実動作検証済み）、`|a| < 2^63`、`0 < b < 2^64`、1 行 8191 bytes 以下。
- relation ID は `uint32`（上限約 `2^32 - 2^28`、free relation 含む）。超過時はラッパーが明示拒否する。
- 200-bit 超で `--poly-file` を省略した場合の自動多項式選択は #39 の対象（`--poly-file` 指定時は完全 Docker 不要）。
- #43（プロジェクトライセンス）は所有者判断により引き続き保留とし、外部ソースコードの新規同梱は行っていない。
