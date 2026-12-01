# #23 アーキテクチャ再設計: 現状整理と実施計画

- 基準: master `8e91fab`（PR #40 マージ後。全Issueの監査基準と同じ）
- 作成: 2026-12-01
- この文書は計画です。性能の改善を主張するものではありません。「確認済み」は現行コードを読んで事実関係を確かめたという意味で、実測した意味ではありません。

## 1. 現行アーキテクチャとIssueの整合性

### 現在の構成

| 層 | 実体 | 主な責務 |
|---|---|---|
| ネイティブ本体 | `src/main.cpp`（約56KB、1ファイル） | CLI、base-m多項式選択、FB生成、タイル列挙、GPU投入（`std::async`、既定6並行）、CPU独立検証（`VerifyPool`）、幾何学的dedup、journal・shard保存、小規模用filter・Gauss消去・平方根 |
| GPU | `src/gpu.cpp`、`src/device_source.hpp`（NVRTC） | ふるい（fused／非fused）、resieve CSR、wide norm、64/128bit補因子（ECM・Brent）、2冪のstream別プール |
| Python | `tools/gnfs.py`、`finish.py`、`polyselect.py` | 大入力: shard取り込み（SQLite）、CADO filter/BW/sqrt と polyselect を **Docker** で実行 |
| テスト | `tests/`、`.github/workflows/cpu.yml` | CPU CI（Windows/Linux）。GPUテストは `manual` タグで手動 |
| 証明 | `proofs/*.lean`（Lean 4.19.0） | ふるい列挙・後処理部品の性質。CUDA実装の正当性証明ではない。ローカルにLeanは未インストール、CIでも未実行 |

### 要件との差

| 要件 | 現状 | 関連 |
|---|---|---|
| Docker/WSLを必須にしない | 200bit超の通常経路はpolyselect・filter・LA・sqrtがDocker上のCADO | #32 #33 #35 #39 #42 |
| Windows/Linuxネイティブ・Bazel・CUDA 13+ | ネイティブ部分は満たす（NVRTC 13.0.2、LLVM toolchain） | — |
| 数学的正当性 | 独立CPU検証・`--audit`・`--exact-audit`はある。**ただし `--sieve-only` の幾何学的dedupは処理順・有限予算に依存**（下記#41） | #41 #9 |
| 計測 | 工程時間・候補数はログにある。VRAM live/reserved、RSS、転送量、shardの一意件数は無い | #44 |
| ライセンス | ルートに `LICENSE` が無い | #43 |

### ブランチ

| ブランチ | 状態 | 扱い |
|---|---|---|
| `origin/Msieve`（637d7f1） | `dae54a4` から分岐。SQLite化前の `finish.py` を前提。Msieveを **GitHubミラー `azet/msieve`** からzip取得 | #42で評価。由来（公式SourceForge SVNとの一致）を#43で確認 |
| `origin/tmp/20261201`（84881ff） | `8e413ed` から分岐した未マージ作業（`large_sieve.py`、CADO ada-sieve patch） | 所有者判断（後述） |
| `origin/docs/agents-development-guidelines` | masterと同一 | 削除候補 |

## 2. Issueごとの状態

分類: **未解決**（現行コードで事実を確認）／**部分的**（一部は既に実装済み）／**統合**（他Issueと重複）／**判断待ち**（所有者または先行Issueの結果待ち）。解決済みのIssueは無い。

| # | 内容 | 状態 | 現行コードでの確認 |
|---|---|---|---|
| 1 | 16K幅でfused無効 | 未解決 | `gpu.cpp:85` `w*4<=48*1024` |
| 2 | 厳密ノルム二次評価 | 未解決 | `wnorm` の d(d+1) 回乗算 |
| 3 | 内部同期・D2H | 未解決・**統合→#25** | `Dev::get` が毎回 `cuStreamSynchronize` |
| 4 | resieve重複走査 | 未解決 | `gpu.cpp:208-213` 固定slot、overflow時にside全体を再実行 |
| 5 | ECM共通計算 | 未解決 | — |
| 6 | 64bit補因子の片側短絡 | 未解決 | — |
| 7 | FB格子変換の再利用 | 未解決・#16と共同設計 | `build_entries` がタイル毎 |
| 8 | 多倍長幅・転送幅 | 未解決・#17と重複部分あり | `layout` が両側共通のL |
| 9 | CPU検証の重複・dedupキャッシュ | 部分的に**統合→#41** | dedupの正しさは#41へ。検証コスト削減だけを残す |
| 10 | head-of-line blocking・OOM再処理 | 未解決・**統合→#24/#27** | `main.cpp:314` 最古futureを待つ |
| 11 | filter後収率でパラメータ選択 | **統合→#30** | — |
| 12 | 再起動・全体走査の繰り返し | 未解決・#33/#38へ統合済み（Issue本文の方針） | — |
| 13 | VRAMプール予約制限 | 未解決。**計測部分は#44で着手** | `gpu.cpp:46-53` 2冪・stream別・上限なし |
| 14 | スコア・bucketの局所化 | 未解決（#1と同時に扱う） | — |
| 15 | 固定resieve slot | 未解決 | `RESIEVE_SLOTS` |
| 16 | FB・Entryの冗長フィールド | 未解決 | `sizeof(Entry)==32` |
| 17 | 補因子・証明書の圧縮 | 未解決 | — |
| 18 | bitmap rank・candidate表現 | 未解決 | `sizeof(Candidate)==24` |
| 19 | FB生成のRAMピーク | 未解決 | `main.cpp:100` partsが関数終了まで残る |
| 20 | CPU参照・auditのメモリ | 未解決 | `cpu_wide` が全点64bit score 2本 |
| 21 | importメタデータの外部記憶 | 移行期のみ。**統合→#33/#38** | Python経路は将来置換 |
| 22 | native後段の疎行列・平方根 | **判断待ち（#42）**。#42でMsieve採用なら `filter.hpp` は小規模オラクル扱いになり、P0の根拠が弱まる | `Rel.odd` が文字列キー |
| 24–28 | 段階別データフロー等の設計 | 判断待ち（#41・#44が先行ゲート） | — |
| 29 | LAバックエンド分離 | 判断待ち（#42） | — |
| 30 | 実測駆動パラメータ | 判断待ち（#44・#42） | — |
| 31 | 境界・データ契約 | **着手（ADR草案）** | `main.cpp` に全責務が集中 |
| 32 | Docker廃止 | 判断待ち（#43→#42） | — |
| 33 | native filtering・Relation Store | 判断待ち（#42） | — |
| 34 | GPU GF(2) LA自前実装 | P2。実測ゲート（LAがE2Eの20%以上など） | — |
| 35 | 依存関係解法・平方根 | 判断待ち（#42・#43） | — |
| 36 | VRAM超過経路 | M2で容量不足が実測されたら | — |
| 37 | マルチGPU境界 | 設計のみ | — |
| 38 | 長時間実行・checkpoint | **部分的**（journal、shardの原子的rename、SQLite取り込みは既存）。fsyncや資源上限は無い | `main.cpp:198-213` |
| 39 | native polyselect | 判断待ち（#43） | — |
| 41 | 順序非依存dedup | **未解決（確認済み）→最初に対応** | 下記 |
| 42 | Msieve評価 | 静的評価は今できる。ビルド・取り込みは#43の後 | — |
| 43 | ライセンス | **所有者判断** | `LICENSE` 無し |
| 44 | 計測基盤 | **着手** | — |
| 45 | GPU差分ゲート | 判断待ち（GPU runnerの有無） | CIはCPUのみ |
| 46 | WDDM TDR | 未解決。まず#44でkernel時間分布を取る | — |

### #41 の確認内容

`main.cpp:282-290` の `duplicate` は、q で見つけたrelationを「より小さいspecial-q p の格子領域に入るなら p で出力済み」とみなして捨てる。次の場合に実際は p で出力されていない可能性がある。

1. **大素因子の上限**: 代数側の大素因子を `o.lp`（両側の最大）で判定している。実際の受理条件は `side_options(o,1).lp`。`lpb1 < lpb0` だと p では落ちるrelationを「出力済み」とみなす。
2. **補因子上限（mfb）を見ていない**: p の格子では q 自身が大素因子として残余に入るが、残余が `2^mfb1` を超えるかを見ていない。
3. **ふるいの近似ゲート**: p 側でスコアの近似判定（FP）を通らなければ候補にならない。
4. **有限予算のECM/Brent**: seed が格子上の位置で決まるため、p では分解に失敗し q では成功することがある。
5. **順序**: 「special-q は昇順」に依存する。#24 の段階別キューや並列化で崩れる。

## 3. 依存関係と推奨順序

```mermaid
graph TD
  I43[#43 ライセンス 所有者判断] --> I42[#42 Msieve評価]
  I43 --> I39[#39 polyselect]
  I42 --> I32[#32 Docker廃止]
  I42 --> I33[#33 filtering/Store]
  I42 --> I35[#35 依存解法/sqrt]
  I42 --> I29[#29 LA分離]
  I42 --> I22[#22 後段メモリ]
  I41[#41 exact dedup] --> I24[#24 段階別フロー]
  I41 --> I26[#26 データ契約]
  I41 --> I27[#27 予算スケジューラ]
  I41 --> I28[#28 収集/filter連携]
  I41 --> I38[#38 checkpoint]
  I41 --> I37[#37 multi-GPU境界]
  I44[#44 計測基盤] --> PERF[#1-#20 局所最適化]
  I44 --> I25[#25 device側制御]
  I44 --> I27
  I44 --> I30[#30 パラメータ]
  I44 --> I34[#34 GPU LA]
  I44 --> I46[#46 WDDM]
  I31[#31 ADR] --> I24
  I31 --> I26
  I41 --> I45[#45 GPUゲート]
  I44 --> I45
  I33 --> I36[#36 容量超過]
  I29 --> I34
```

### マイルストーン

| 段階 | 内容 | 完了の目安 |
|---|---|---|
| M0 ゲート | #41 実装、#44 最小計測、#31 ADR草案、#42 静的評価、#43 判断材料 | dedupの順序非依存テストがCPU CIで通る。ベースラインJSONが残る |
| M1 Docker不要E2E | #43決定 → #42 ビルド・比較 → #32、#33/#35 の最小構成、#45 手動ゲート | 固定poly-fileでWindows/LinuxともDocker無しで因数まで到達し、積=Nを検証 |
| M1.5 単一GPU効率 | #44のstage shareが大きい順に #13、#1/#14、#15、#16/#7、#17/#8、#3/#25 | 同一領域・同一seedでrelation集合が一致し、計測で改善を確認 |
| M2 大規模 | #38、#27、#24、#36、#39、#30、#28。#34は実測ゲートを満たした場合のみ | 24GiB予算での部分ベンチ（完走と区別して記録） |

## 4. 追加・修正・統合すべきIssue

**統合（Issueは閉じず、主担当を明記）**
- #3 → #25、#10 → #24/#27、#11 → #30、#21 → #33/#38、#9 のdedup部分 → #41

**修正**
- #23 の子Issue一覧は優先度が古い（#32 #33 #34 #38 を P0 と書いているが、各Issueのタイトルは P1/P2）。一覧を更新する。
- #22（P0）は #42 の結論で範囲が変わる。#42 の後に再評価する。
- #13 の「requested/reserved等の計測」は #44 の allocator ledger と同じ作業なので、#44 側で実装したと記録する。
- #42 に「Msieveの取得元がGitHubミラー（azet/msieve）。公式配布物との一致確認」を追加する。

**新規候補**
- Lean証明の再検証をCI（またはリリース前手動ゲート）に入れる。現在 `proofs/verify.py` は自動実行されていない。
- exact dedup化でshardのraw件数が増える（重複を含む）。ディスク・取り込み時間の増分を #44 で計測し、#33 の外部sort設計の入力にする。
- 未使用ブランチ（`tmp/20261201`、`docs/agents-development-guidelines`）の整理。

## 5. 計測計画

**固定条件**: 同一 commit、入力、多項式、探索領域（q範囲・タイル形状・タイル数）、seed、予算。NVRTCキャッシュ cold/warm を分ける。`GNFS_PROFILE` は同期を入れて性能を変えるので基準測定では使わない。3回以上の中央値と最小・最大を記録する。

| 入力 | 用途 | 状態 |
|---|---|---|
| S1: `1000000016000000063`（60bit） | CPU/GPU差分、dedup順序テスト | すぐ測れる |
| S2: 自前生成の160bit半素数（seed固定） | 小規模E2E | すぐ測れる |
| S3: RSA-129 `polys/rsa129.poly`、q∈[1000000,1003000]、220タイル | 収集の定常性能 | すぐ測れる（収集のみ） |
| S4: 未知入力（seed固定で生成した100–130桁） | 過適合の確認 | polyselectにDockerが要るため、#39/#42の後 |

| 指標 | 取得方法 | 状態 |
|---|---|---|
| 全体wall・工程別時間（FB、収集、検証、保存） | ネイティブのログ行（既存） | 既存 |
| unique relations/s | shard全体の正規化(a,b)集合（`tools/bench.py`） | 今回追加 |
| 候補通過率・cofactor成功率 | 既存の進捗ログ（residual_candidates、gpu_rejected_sides等） | 既存 |
| GPUメモリ live/reserved peak | プールの台帳（今回追加） | 今回追加 |
| H2D/D2H 転送量 | プールの台帳（今回追加） | 今回追加 |
| ホストpeak RSS / working set | `tools/bench.py` が子プロセスから取得 | 今回追加 |
| GPUカーネル時間 | Nsight Systems、またはCUDA eventの非同期計測 | 未計測（次段） |
| filter後excess・行列サイズ・nnz | CADO（Docker）またはMsieveのログ | Docker不要化（M1）まで未計測 |
| ディスクI/O | shard総バイト数のみ | 一部 |
| checkpoint/再開のオーバーヘッド | 中断→再開の時間差 | 未計測 |

## 6. 最初に着手するIssue: #41

- 正当性の問題で、#24 #26 #27 #28 #37 #38 の先行ゲートになっている。
- 外部コードもライセンス判断も要らない。
- CPU CIで再現・検証できる。
- 下流（CADO filter、Msieve filter、ネイティブE2Eの `seen`）は既に (a,b) で厳密に重複を除くので、収集側の推測dedupを既定で止めても正当性は下がらない。代償はshardのraw件数の増加で、これは#44で計測する。

続いて #44 の最小計測（プール台帳＋計測スクリプト）を入れ、その後 #31 ADR草案、#43 判断材料、#42 静的評価を文書にする。

## 7. 所有者による判断が必要な事項

1. **プロジェクトのライセンス（#43）**。候補と制約は `docs/LICENSE-DECISION.md` に整理する。AIは選ばない。
2. **Msieveの採用範囲（#42）**。#43の決定後にビルド・比較してから判断。
3. **幾何学的dedupを残すか**。今回は既定で無効にし、診断用の環境変数でのみ有効化できる形にする。完全に削除してもよい。
4. **GPU CI（#45）**。self-hosted runnerを用意するか（費用・セキュリティ）、手動ゲートにするか。
5. **M2の予算**。手元はRTX 4090（24GB）なので96GiB相当の試験はできない。
6. **`tmp/20261201` ブランチの扱い**（マージ・破棄・保留）。
7. **GitHub上のIssueの更新**（コメント・統合・Close）。今回はローカルの変更だけで、GitHubへの書き込みはしていない。
