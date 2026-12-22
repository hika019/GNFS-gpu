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
| 1 | 16K幅でfused無効 | **Closed（PR #57, #64）**。DRAM read/write減少、実サイズbitmap全word一致、同一全領域の収率・fallbackを確認 | `validation/issue1/README.md` |
| 2 | 厳密ノルム二次評価 | 未解決 | `limbs.hpp` `wnorm` の d(d+1) 回乗算、`wide_pack` 再計算 |
| 3 | 内部同期・D2H | 未解決・**統合→#25**（reject D2H部は#17連動） | `Dev::get` が毎回 `cuStreamSynchronize` |
| 4 | resieve重複走査 | **Closed（PR #58）**。side 0 bucket再利用・`dense_rows` 32bit行合同式でkernel時間 S3 −14%・16K −50% | `validation/step5c/README.md` |
| 5 | ECM共通計算 | 未解決 | 64bit `ecm` 毎curve `prime(q)`、128bit `powers` 毎tile生成・状態非引継 |
| 6 | 64bit補因子の片側短絡 | 未解決 | `cof_select` が両側 pending を単一 `cof_coop` 投入 |
| 7 | FB格子変換の再利用 | **Closed（PR #60, #65）**。inflight Entry/trial 共有＋構築・lock 計測・45条件CPU監査 | `validation/issue7/README.md` |
| 8 | 多倍長幅・転送幅 | 未解決・#17と共同設計 | `layout` が両側共通のL、`WMAX=64` |
| 9 | CPU検証の重複・dedupキャッシュ | **完了条件充足（本PRマージでClose）**。素因子冪集約・冗長 `Big` 全積再計算の廃止・`lpb1` 整合・格子基底キャッシュと `__int128` 逆変換・hit率計測 | `src/main.cpp`, `src/verify_helpers.hpp` |
| 10 | head-of-line blocking・OOM再処理 | 未解決・**統合→#24/#27** | `main.cpp` 最古 `inflight.front()` 待ち |
| 11 | filter後収率でパラメータ選択 | **統合→#30** | `core.hpp` `cofactor_margin` 両側 max |
| 12 | 再起動・全体走査の繰り返し | 未解決・**統合→#33/#38** | `gnfs.py` 追加収集時の再起動・FB再生成 |
| 13 | VRAMプール予約制限 | 未解決。**計測部分は#44で実装済み** | `gpu.cpp` 2冪・stream別・上限なし |
| 14 | スコア・bucketの局所化 | 部分的（PR #57/#64 で 16K 区間化・spill 救済済み。packed bucket・row-band・非fused片側化・16bit飽和は未実施；`w>2^21` バグは #66/PR #68） | `validation/step5b/README.md`, `validation/step5-entry/README.md` |
| 15 | 固定resieve slot | **Closed（PR #58）**。16 inline slot＋queue、in-place CSR、32/64bit offset、bounded chunk | `validation/step5c/README.md` |
| 16 | FB・Entryの冗長フィールド | **Closed（PR #59, #60）**。`DeviceEntry` 16byte＋`ExceptionEntry` 28byte分離＋inflight共有 | `validation/step5d/README.md`, `validation/inflight/README.md` |
| 17 | 補因子・証明書の圧縮 | 未解決（#8と共同設計） | `ores` `no*2*L`・reject含む全 `no` 件 D2H |
| 18 | bitmap rank・candidate表現 | **Closed（PR #63）**。bitmap prefix融合・count分離 | `validation/issue18/README.md` |
| 19 | FB生成のRAMピーク | **Closed（PR #51）**。segment即時解放・CPU `q>B` 非コピー化 | `src/main.cpp` `factorbase()` |
| 20 | CPU参照・auditのメモリ | **Closed（PR #62）**。CPU score/rank分割・exact bitset化 | `validation/issue20/README.md` |
| 21 | importメタデータの外部記憶 | 移行期のみ・**統合→#33/#38** | `tools/finish.py` `_prepare` の全 shard 名保持 |
| 22 | native後段の疎行列・平方根 | **判断待ち（#42）**。#42でMsieve採用確定なら `filter.hpp` は小規模オラクル扱いへ再評価 | `Rel.odd` 文字列キー |
| 24–28 | 段階別データフロー等の設計 | 判断待ち（#31 ADR-0001 承認済み、#41 Closed、#44/#42 残ゲート待ち；#25 は10%ゲート未達で据え置き） | — |
| 29 | LAバックエンド分離 | 判断待ち（#42） | — |
| 30 | 実測駆動パラメータ | 判断待ち（#44・#42・#39） | — |
| 31 | 境界・データ契約 | **P0 ADR-0001 承認済み（2026-12-07）**。P1 段階分離は後続 | `docs/adr/0001-module-boundaries.md` |
| 32 | Docker廃止 | 部分的（`--poly-file` 後段は Msieve 既定済み。中規模差分比較 #42・大入力 polyselect #39 が残る） | `tools/msieve.py`, `docs/adr/0002-msieve-postprocessing.md` |
| 33 | native filtering・Relation Store | 部分的（SQLite `ExactRelationStore` + Msieve `-nc1` 稼働済み。c130評価・37/27bit衝突対策・#21統合が残る） | `tools/msieve.py` |
| 34 | GPU GF(2) LA自前実装 | P2。実測ゲート（LAがE2Eの20%以上など） | — |
| 35 | 依存関係解法・平方根 | 部分的（Msieve `-nc2`/`-nc3` 小規模稼働済み。c130評価・大規模LA再開が残る） | `tools/msieve.py` |
| 36 | VRAM超過経路 | M2で容量不足が実測されたら | — |
| 37 | マルチGPU境界 | 設計ADRのみ（未着手） | — |
| 38 | 長時間実行・checkpoint | **部分的**（journal、shard原子rename、SQLite、Msieve `-ncr`形式検査）。fsync方針・実大規模LA再開・資源上限・overhead計測が残る | `src/main.cpp`, `tools/msieve.py` |
| 39 | native polyselect | 判断待ち（#43保留中、Docker任意経路維持） | `tools/polyselect.py` |
| 41 | 順序非依存dedup | **Closed（PR #47, #52）** | `src/main.cpp`, `tools/msieve.py` |
| 42 | Msieve評価 | 部分的（SVN r1136統合・小規模同一行列比較完了。c130十分集合でのfilter/LA/sqrt・同一行列比較・大規模LA再開が残る） | `docs/MSIEVE-EVAL.md`, `docs/adr/0002-msieve-postprocessing.md` |
| 43 | ライセンス | **保留（所有者判断）**。依存表を現行 `MODULE.bazel` へ同期済み | `docs/LICENSE-DECISION.md` |
| 44 | 計測基盤 | 部分的（収集側 CUDA event・`Ledger`・`//:bench` 完了。後段内訳・工程別RSS・checkpoint overhead・M1/M2予算 manifest が残る） | `docs/MEASUREMENT.md` |
| 45 | GPU差分ゲート | 部分的（Ubuntu `nvrtc_smoke` は PR #67 で復帰。手動レビューと WSL2 の記録方法を文書化。実機結果の確認は未完了） | [CI と PR の検証記録](CI.md#gpu-review) |
| 46 | WDDM TDR | 部分的（31分同時負荷 TDR 0・強制終了再開済み。128bit `cof_wide_split` の250ms超過分割・実reset復旧が残る） | `validation/step4/wddm45/README.md` |
| 54 | 低消費電力GPU効率調査 | **完了条件充足（本PRマージでClose）**。既存ncu統合・現行masterでの#25再評価・残課題引き継ぎ完了 | `validation/step5-entry/README.md` |
| 55 | c130 `qmin` 再評価 | 未解決（#42 c130後処理の後に #11/#30 と合わせて実施） | `src/main.cpp` |
| 66 | fused `w>2^21` 列座標切詰 | PR #68 レビュー待ち（`Closes #66`） | `src/wide_device.cuh`, `src/gpu.cpp` |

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

## 8. 実施順とPRの予定（2026-12-01 更新）

所有者の判断を反映した順番です。計測結果によって入れ替えることがあります。

- Linux環境での計測（性能・RAM・VRAM等）は、Issueを閉じる条件に含めない。Windowsで得た検証・計測結果で判定し、他の条件は引き続き満たす。
- 完了条件を満たしたPRだけ `Closes #N` にし、それ以外は `Refs #N` にする。
- Docker上のCADO-NFSは比較用の任意経路として残す（#42の比較に使うため）。

### 進行中

| PR | 対象のIssue | 状態 | CloseするIssue |
|---|---|---|---|
| #50 | #32（後処理の既定をMsieveに、Docker不要化） | レビュー待ち | なし（#32は下の2番で閉じる） |
| （次） | #19（FB生成時のホストRAMのピークを下げる） | 作業中 | #19 |

### これからの順番

| 順 | PRで扱う範囲 | 理由・依存 | CloseするIssue |
|---|---|---|---|
| 1 | CIの修正（Windowsのテストのパス比較、Ubuntuの `nvrtc_smoke`） | masterのCIが11月30日から赤いままで、新しい不具合が混ざっても気づけない。Linuxは後回しなので、`nvrtc_smoke` はLinuxだけ一時的に除外する案 | なし（#45の一部。必要なら新しいIssueを作る） |
| 2 | #42: c130相当の自前生成の数で、同じrelation・同じ行列をMsieveとCADOに通して比較し、ADRで採否を決める | #32の残りの条件（中規模での工程ごとの差分検証）と同じ作業。#41・#44の残りには依存しない | #32、#42 |
| 3 | #41の残り（shuffle順での試験、失敗→再試行の試験） | 完了条件の残りがこれだけ | #41 |
| 4 | #44の残り＋#46の計測部分（同期無しのカーネル時間、計測のオーバーヘッド、cold/warm） | 5以降の優先順位を、工程ごとの時間の割合で決めるため | #44 |
| 5 | 単一GPUの効率化。4の計測で時間の割合が大きい順に、1つのPRで1テーマ | コードが重なるものは同じPRにまとめる | 各Issue |
| 5a | #13（VRAMプールの予約を制限する、サイズ区分） | | #13 |
| 5b | #1＋#14（16K幅でのfused、スコアの局所化） | 同じふるいのコード | #1、#14 |
| 5c | #15（resieveの固定slot）、#4 | | #15（#4は内容次第） |
| 5d | #16＋#7（Entryの圧縮・再利用） | 同じEntryのコード | #16、#7 |
| 5e | #17＋#8（補因子・残余の幅を縮める） | 同じデータ表現 | #17、#8 |
| 5f | #18、#20、#2、#5、#6 | 単独で扱える | 各Issue |
| 6 | #22、#33、#38、#12・#21の統合 | 2のADRの後に、Msieveで足りない部分だけを作る | 内容次第 |
| 7 | #31の段階的な分離（Relation StoreとVerification） | 6と同時に、触る部分から進める | #31（ADRの合意が前提） |
| 8 | #24・#26・#27、#10・#3・#25 | #41の完了と、4の計測が前提 | 内容次第 |
| 9 | #39（Msieve `-np`）、#30・#11・#55、#28 | #55（c130のspecial-q開始値を、収集全体の有効収率で再評価）は2の後に#11と合わせて扱う | 内容次第 |
| 10 | #36、#34、#37 | 実測で必要性が確認された場合だけ。#37は設計だけ | 内容次第 |

### 保留

- #43 ライセンス
- #45 GPU CIの方式
- Linuxでの確認
- MsieveのCUDA版（NVRTCでPTXを作る方針。MSVCやシステムのnvccは使わない）
- #46 の残り（dispatch分割、他工程の試験、実際のdriver reset後の復旧。4の後に実施した30分同時負荷試験は下記）

### 順3までの実施記録（2026-12-02 JST）

| 順 | 今回の到達点 | Issueの扱い |
|---|---|---|
| 1 | Windowsのpoly-file比較をPath同士に修正。Ubuntuだけnvrtc_smokeを一時除外し、Windowsでは継続。Windows CPUテストとビルドを検証 | Refs #45 |
| 2 | PR #50の変更を作業ブランチに取り込み。小規模で同一relation・同一行列の比較に成功。新規c130入力は30分枠で収集と両filterを試行したが関係式不足。ADR-0002に暫定判断と残条件を記録 | #32・#42はCloseしない |
| 3 | 固定seedのshuffle、保存失敗→再試行、SQLite出力失敗→再試行を追加。有限Brent予算で先行qが失敗する36例も確認し、canonical unionとraw multiplicityの保存を検証 | #41の残条件を検証済み。PRマージでClose予定 |

詳細: `docs/adr/0002-msieve-postprocessing.md`、`docs/MSIEVE-EVAL.md`、
`validation/arch-through3/`。順2の中規模LA/sqrt比較は残っているため、順3まで全完了したという記録ではない。

### 順4の実施記録（2026-12-02 JST）

- #52マージ後のmaster `5282732`から、非同期CUDA event計測と固定領域の比較を実装。
  CPU CIにeventの寿命・容量・回収順序、cache制御、集計・証明書hashの試験を追加した。
- S3のoff/on×cold/warmを各3回測定。集合・証明書の差分0、drop/pending 0。
  1/16計測のwarm native overhead中央値は+0.019%で、暫定5%目標を満たした。
  全件計測は+11.4%だったため、分布確認と低overheadの基準測定を分ける。
- GPU処理量の推定内訳はS3でsieve約50%、resieve約33%。この領域では両工程を次の調査候補とする。
  既知128bit補因子の小さなfixtureではcofactorが約99.85%となり、入力によって優先工程が変わる。
- #46の計測例として、S3の全件最大8.87ms、128bit fixtureの`cof_wide_split`最大364.95msを記録。
  後者は暫定250ms予算を超える例。初回時点では30分試験・再開検証は未実施だった。
- #44の収集側計測ゲートは検証済み。WDDMのプロセスVRAM、工程別RSS、中規模後段の比較や
  M1/M2全工程予算は残っているため、#44もこのPRではCloseしない。順2の残りも引き続き保留。

手順と解釈は `docs/MEASUREMENT.md`、計測結果と再生成用fixtureは `validation/step4/`。

### 順4の追加検証と順5の入口（2026-12-02 JST）

- GPU使用上限45分の指示に対し、約40分6秒でGPU実行を完了。31分11秒の同時負荷を含む
  2,606実行はexit 0、証明書一致、計測drop/pending/追加同期0。SystemのDisplay/nvlddmkm照会も0件。
- process強制終了後の再開は成功し、保存済み6 shardのhash/mtimeは不変。
  実際のdriver resetは発生させていない。128bitのevent最大748.786ms、少なくとも50%が250ms超で
  p99目標未達のため、#46の対策・他工程・reset後の復旧条件は残る。
- S3のPDH Dedicated Usage観測最大は2,703,400,960 bytes。短命128bitプロセスは観測できず、
  これを全生存期間のresident VRAM上限とはしない。#44の残りは引き続きOpen。
- 計測offのinflight 1/3/6を各3回比較し、全証明書一致。native中央値は17.8146/12.7047/12.0037秒。
  6は現行既定なので、既定設定からの高速化を実装したという結果ではない。
- **順5の入口は #54**（低消費電力時のGPU効率調査）。timelineとkernel内部指標で原因を切り分ける。
  待ちが支配的で#25のゲートを満たすなら、順8の#3/#25の該当部分を前倒しする。
  kernel内部が支配的なら、S3の時間割合が大きいsieve #1/#14とresieve #15/#4から選ぶ。

追加の証跡・再現条件・測定の限界: `validation/step4/wddm45/README.md`。

### 順5入口（#54）の調査記録（2026-12-02 JST）

- 順4と同じバイナリで、S3をwarm・event計測offのままNsight Systemsで記録した。
  全1760タイルの記録はCUPTIのbuffer不足で欠落したため、shard再開で100タイルの区間
  （tile 0/800/1600から）を記録し、全区間で欠落0・shard一致を確認した。コード変更はしていない。
- 定常状態のGPUは時間の約91%で稼働し、空きは約9%（計測なしの推定で6〜11%）。
  空きは1タイル約30回の短い隙間（中央値約10µs）で、多くはlaunch発行中か同期の戻り待ち。
  inflight 12は6に対しnative中央値−1.3%で範囲が重なり、改善とはいえない（証明書は全run一致）。
- kernel時間はsieve約66%（fusedのbucket_walk約50%、row_pre_mark約14%）、resieve約24%、
  cofactor約8%。上位kernelはgridが大きく、spillなし。SM clockは約2685MHz、電力は約247W。
  Nsight Computeはカウンタ権限がなく（ERR_NVGPUCTRPERM）、occupancyの実測・warp stall・
  DRAM帯域は未計測。
- 128bit fixtureは`cof_wide_split`がGPU時間のほぼ全部を占めるが、gridが約6ブロックで、
  SMがほぼ空のまま長く動く。S3とは別の問題として#46・#17/#8で扱う。
- **提案（所有者の確認待ち）**: 順5は5b（#14、#1と同じ範囲）のfused sieveのbucket表現・局所化から始める。
  次点は5c（#15/#4）。#3/#25は、待ちが#25のゲート10%を明確に超えないため前倒ししない。
  sieveを速くすると空きの割合が上がるので、5bの後に同じ手順で再測定して判断する。
  S3は8192幅なので、#1の16K幅の部分は今回の計測の対象外。

証跡・再現手順・限界: `validation/step5-entry/README.md`。

### 順5bの実施記録（2026-12-02 JST）

- fused sieveのbucket_walkは、行カウンタへのglobal atomicの集中が主因だった（atomicを外すと
  side 1の疎なentryの時間が0.654秒から0.145秒、atomicだけ残すと0.563秒。ncuは使えないため変種で比較）。
  warpごとに別の64行chunkを持たせ、warp内の同じbucketへの書き込みを1回のatomicにまとめた。
  FK群はentryごとに1 threadにし、FK基底のないentryだけを別のlaunchで処理する。
- 満杯のbucketは上限付きのspill poolへ入れ、溢れた行だけを救済する。S3の220タイルで
  2.3%あったタイル全体のfallbackは0になった。
- 16K幅は、行を8192列の区間に分けてfusedで処理する（論理タイル・候補ID・seedは不変）。
  64 KiBのshared memory opt-inも試したが、wallの差はばらつきの範囲で、どの幅でも動く区間方式を選んだ。
  FK境界（fk_min）はfused有効時にw×128からw×32へ変えた。resieveも同じ境界を使う。
- 同じセッションで旧master（d8cedb5）と交互に各3回。S3のnative中央値は11.785秒→7.112秒、
  一意relation/秒は1.66倍、reserved peakは2.35GB→1.34GB。16K（16384×8192、440タイル）は
  20.139秒→6.100秒、3.30倍、requested peakは6.92GB→2.80GB。全runで関係集合と証明書が一致した。
- 未実施: count＋prefix sumによる詰めたbucket、row-band単位の処理、非fused経路の片側ずつの処理、
  16bitスコア。DRAMの読み書き量は計測できていない。このため#14は完了条件を全部は満たしていない。
  #1は、DRAM bytesを除く条件を満たした。
- 再測定（nsys、S3 tile 800〜899）ではGPU稼働92.8%、kernel時間はsieve約53%、resieve約33%、
  cofactor約11%。次はbucket_walkのFK群のatomic、row_pre_mark、resieve（5c）が候補。

証跡・再現手順・限界: `validation/step5b/README.md`。

### 順5cの実施記録（2026-12-02 JST）

- まずmasterで5bの後の時間配分を測り直した（nsys、100タイルの定常区間）。kernel時間のうちresieveはS3で32.0%、
  16Kで34.5%（walk_fkとwalkが大部分）で、15%を大きく超えていたため実装に進んだ。
- fused sieveのside 0はside 1の生存点だけをbucketに書く。最終候補はその部分集合なので、bucketのrecordと一緒に
  素数も保存し、side 0のresieveはこれを走査するだけにした（side 0のroot walkは0）。このためside 0のbucketは
  resieveまで残り、枠を1/8から1/32に小さくしてreserved peakの増加を抑えた。
- 固定の64 slotをやめ、1候補16 slotと上限付きのqueueにした。溢れた組だけを置き直し、side全体の再実行は
  queueが溢れたときだけにした。slotの領域は1候補あたり256 bytesから72 bytesに減った。
  さらに256点に1 bitの粗い候補mapで、ほとんどのhitをbitmapを読む前に捨てる。
- 同じセッションでmasterと交互に各3回。S3のnative中央値は7.091秒→6.286秒（一意relation/秒は1.13倍）、
  16Kは6.433秒→5.217秒（1.23倍）。reserved peakの増加は約1%。全runで関係集合と証明書が一致した。
  nsysではresieveのkernel時間がS3で−45%、16Kで−52%になり、割合は約21%に下がった。
- 1候補のhit数はside 0で平均4.5・最大13、side 1で平均10.4・最大22。queueの作り直しは0回、重複hitは0.2%以下。
  side 1もbucketから作る案はresieveが速くなるがVRAMが約2倍になるため採用しなかった。
  count→scan→emit、slot 8以下、resieveのFK化、resieveのwalk_fkの1 entry 1 thread化も効果がないか遅かった。
- #15は、大きな`--all`でのbounded chunkとCSR offsetの32bit化が残るため、完了条件を全部は満たしていない。
  #4は、dense trialの削減、reciprocal、dedupが未実施。どちらもこのPRではRefsにとどめる。
- 次の候補: sieve（bucket_walkとrow_pre_mark）が再び最大。S3ではGPUの空きが10%付近になったため、
  #3/#25の再評価も候補になる。

証跡・再現手順・限界: `validation/step5c/README.md`。

### 順5cの追補（2026-12-03 JST）

- 所有者の指示で、#15・#4の受入条件を一つずつ満たし直した（commit 7d502d7）。CSRはinline slotのバッファの中に
  詰めて作り、slotと別のCSRを同時に持たない。filterの直後に両sideのCSRを詰め直し、cofactorの前に大きい方を解放する。
  CSR offsetは、1候補のhit数の上限から32bitで足りると分かるときだけ32bitにし、書き込みのたびに上限を確かめる。
  候補が2^21を超えるタイルは行で分割する（`--all`は篩う前に分割）。
- denseの素数は、normの多倍長除算の代わりに、篩と同じ格子の行合同式を32bitで調べる。dense部分のkernel時間は
  S3で13.75→8.65 ms/100タイル、同じバイナリの交互A/Bでwallは試し割りよりS3 6.88→6.37秒、16K 5.29→5.16秒。
  (a,b)の合同式は速くならず採用しなかった。stripの除算は2倍にしても時間が変わらず、dedupで除ける仕事は0.2%程度
  なので、FBへの逆数とdedupは採用しない。
- `--all`はS3の全1760タイル（499秒、requested 2.04 GB、reserved 3.17 GB、RSS 175 MB）と16Kの全440タイル
  （590秒、2.05 GB、3.15 GB、198 MB）で完了。chunkなしでは2タイルでreserved 14.2 GBだった。
  `--audit`はCPUの参照篩が1タイル175秒（全領域で約86時間）、`--exact-audit`はさらに重く、全領域は実行できない。
  auditの正しさはprime power・projective・special-qを含む試験で確認した。
- masterと交互に各3回: S3 native 7.466→6.922秒（0.927）、16K 6.346→5.341秒（0.842）。全runで関係集合と証明書が一致。
- 判定: #15は全領域のauditを除いて条件を満たす。#4は条件を満たす（exact auditは試験の範囲）。
  Closeするかは所有者の判断（全領域のauditを条件に含めるかどうか）。

証跡: `validation/step5c/README.md`の「追補」。

### PR #58マージ後の選定（2026-12-03 JST）

- closed PR #58/#57/#56/#53とopen issueを再確認した。#58は`069bf77`へマージされ、#4・#15はClosed。
  最終実装`7b032bf`の追加検証は`validation/step5c/README.md`の追補2に記録されている。
  初期の「#4は未実施」という記述は当時の状態で、最新の判定ではない。
- 次は順5d（#16・#7）のEntry表現・再利用を選定し、`codex/arch-5d-entry-cache`を作成した。
  CPU参照の32-byte Entryは維持し、GPU通常rootは16-byte descriptor、例外は28-byte別表へ分ける。
  同じFB・格子基底・幅のEntry/trial表のimmutable cacheも試作し、eventとreaderの所有権を検証した。
  ただしS3全領域でwallが+5.5%となったため本体採用は見送り、再現用patchに残す。#7はOpenのまま。
- `q_tiles=1/4/16`、cache eviction、複数stream、内部chunk、例外表overflowを独立CPU参照と比較する。
  時間・VRAMは同じ論理領域の旧新A/Bで判定し、生成回数の削減だけを高速化とはしない。
- #13（全VRAM予算）、#17/#8（残余幅）、#20の未対応部分は引き続き別のOpen課題として扱う。
  この段階では#7・#16を自動Closeする判定はしていない。

証跡・再現手順: `validation/step5d/README.md`。

### 順5cの追補2（2026-12-03 JST）

- 最終コード7b032bfのまま、#4の受入条件を測定で確かめ直した（コードは変更していない）。テストはBazelのcacheを使わず、
  CPU CIの16件、`//:nvrtc_smoke`、`//:gnfs`のbuild、GPUの`//:advanced_gpu`・`//:gpu_e2e`・`//:fused_gpu`を最終コードで実行した（結果は`validation/step5c/README.md`の追補2）。
- dense判定のコスト（nsys、100タイル窓、masterと比較）: kernel時間はS3で13.49→11.63 ms（−14%、dense_prepと残りのtrial_hitsを含む）、
  16Kで81.90→40.73 ms（−50%）。ncuでは1候補・1根あたりの命令が約198→約64に下がり、side 1のdense kernelは−39%、side 0は−56%。
  side 1の判定の数は673→1,124（16Kは1,227→2,039）に増えており、判定数の削減ではなく1回あたりのコストの削減である。
- end-to-endは、masterとの交互A/B（各7回）でS3は7.141→6.999秒（0.980、p=0.29、範囲が重なり有意差なし）、16Kは6.128→5.200秒
  （0.849、p=0.012）。dense判定だけを切り分けた同じバイナリのA/B（各7回）でもS3は差なし（6.455→6.745秒、p=0.15）、16Kは5.322→5.174秒
  （−2.8%）。S3ではdense判定がGPU busyの約4%にすぎず、end-to-endの改善は確認できなかった。
- issueの代案: 行合同式を採用。(a,b)合同式、候補行のsparse intersection（dense判定の約53倍遅い）、batch remainder tree（試し割りの約1.5倍遅い）、
  FBのreciprocal表（stripのDRAM readが約2.2倍、S3で+11%遅い、VRAM +50 MiB）は試作して測定し、不採用にした。各方式の正確さの条件
  （根集合の完全性、projective・素数冪・special-q）はREADMEに記した。
- 実サイズのS3タイル（B=6M、8192×4096）の`--exact-audit`は600秒の枠で完了せず（RSS 185 MB、CPU 11,702秒）、同じ幾何の8行からの見積もりは約2.4時間。
  GPUはほぼ使わないCPU律速の処理で、完走させるコマンドをREADMEに残した。16Kの1タイル（1.34億点）の`--audit`は362.8秒で完走し、
  282件の関係式がmasterの参照shardと一致した。
- 判定: #4は、全方式の測定、候補ごとの指標、等価性（S3・16K・128 bit fixture）、kernel単位のコスト削減を満たす。未達は、実サイズタイルのexact audit
  の完走と、S3のend-to-end wallの改善（確認できず）。Closeするかは所有者の判断。

証跡: `validation/step5c/README.md`の「追補2」。


### 2026-12-03: PR59後のinflight共有

- PR #59はmaster `98fad00`へマージ済み。新ブランチ`codex/inflight-entry-sharing`で#16の残りを対応した。
- 完了済みqを保持するLRUを使わず、同じjob/FB・basis・side・幅・追加rootの実行中streamだけでEntry/trial tableを共有する。
  初期化event、読取り完了までの所有権、完了済み共有buffer専用pool、q_tiles=1/inflight=1のbypassを実装した。
- S3全1760tileでは構築3520→581..599回（約83%減）。wall中央値6.61531→6.61710秒、予約peak中央値1.25226→1.25265 GB。
  高速化やS3のVRAM削減とは判定しない。q_tiles=1/4/16とinflight=1/4/6で順序付きcertificateが一致した。
- #16の圧縮側の受入証跡はPR59、inflight共有の寿命・実予約量・同値の証跡は`validation/inflight/README.md`にまとめる。
  #7の永続cache、resident lock範囲縮小、異なるqのblock単位消費は未採用。#13の全VRAM予算管理は別課題。

### 2026-12-04: #7の受入条件を確認

- PR #64はmaster `d4e633b`へマージ済みで、#1はClosed。
- PR #60の実行中Entry/trial共有を対象に、q_tiles=1/4/16と内部分割のhit率、raw構築数、生成root数、
  index/resident lock待ち・保持時間、全体reserved VRAMをON/OFF各3回で記録した。
  q_tiles=4/16のraw構築は1760→540、7040→850。全対照で順序付きcertificateとrelation集合が一致した。
- q_tiles=1の長い対照では未計装master 7.57201秒、final ON 7.47797秒、OFF 7.52457秒（native中央値）。
  この条件では退行を観測しない。q_tiles=4は約1.9%遅く、内部分割はreserved peakが約101 MB増えるため、全体高速化・VRAM削減とは判定しない。
- bench_unit/inflight_gpu/advanced_gpuを最終sourceでcacheなし実行し、3件PASS（CPU参照auditは45条件）。
  #7は受入条件を満たし、この検証PRのマージでCloseする。永続LRU・batch inversion・resident lock範囲縮小は任意の改善案であり、追加のClose条件にしない。
  Linux計測は所有者の指示によりClose条件から除外する。

証跡・全コマンド・binary hash・各run: [validation/issue7/README.md](../validation/issue7/README.md)。

### 2026-12-07: #54 完了（既存 ncu 統合・#25 ゲート再評価・残課題引き継ぎ）と ADR-0001 承認

- **ADR-0001（#31）**: 所有者承認を反映し、[docs/adr/0001-module-boundaries.md](adr/0001-module-boundaries.md) の状態を「承認済み」へ更新。P1 段階分離へ進める状態にした。
- **#43 依存表同期**: ライセンス決定自体は保留のまま、[docs/LICENSE-DECISION.md](LICENSE-DECISION.md) の依存表を現行 `MODULE.bazel`（本家 SVN r1136、`gmp 6.3.0.bcr.5`、`zlib 1.3.1.bcr.5`）の実態へ合わせた。
- **Ubuntu `nvrtc_smoke`（#45）**: PR #67 で Linux `libnvrtc-builtins.so.13.0` ピン留めを修正し、Ubuntu CI で `//:nvrtc_smoke` を再有効化・マージ済み（`c9c217e`）。
- **#54 既存 Nsight Compute 統合と現行 `master`（`c9c217e`）での `#25` 再評価**:
  - 順5c・5d・#18・#1 の既存 ncu データ 4 件を [validation/step5-entry/README.md](../validation/step5-entry/README.md) へ統合し、S3/16K の低消費電力要因がホスト待ちではなく、**メモリレイテンシ／scoreboard 待ち**（resieve/strip で `long_scoreboard` 16–42%・`wait` 19–49%、16K `row_pre_mark` 418–429 MB read、`bucket_walk` 225–305 MB 散乱 write）と **小グリッド／負荷偏りによる低 achieved occupancy**（`bucket_walk` FK 23.7%・rare 7.2–7.7%、`wide_strip_csr` 7.4–12.9%）であることを確定した。
  - 現行 `master`（`c9c217e`）での非重複カーネル時間比率は **S3-8K で sieve 56.1% / resieve 22.6% / cofactor 14.0%**、**S3-16K で sieve 70.9% / resieve 17.4% / cofactor 8.3%**（[validation/step5-entry/master-recheck-20261207.json](../validation/step5-entry/master-recheck-20261207.json)、全 run 証明書 hash は Windows 参照と一致）。
  - **`#25` ゲート判定**: Windows ネイティブの GPU 空き率は S3 7.87% / 16K 4.23% であり **10% ゲート未満**。WSL2 上でも `inflight=6→12` は −3.3%（VRAM 1.91倍）に留まるため、`#25`（デバイス側制御）は前倒しせず **順8据え置き** とする。
- **#54 残課題の引き継ぎ先**:

| 観測されたボトルネック・残課題 | 引き継ぎ先 Issue | 備考 |
|---|---|---|
| 16K `row_pre_mark` DRAM read（418–429 MB）・`bucket_walk` 散乱 write（225–305 MB）・FK 低 occupancy（23.7%） | **#14** | 順5b 残り（packed bucket / row-band / 非fused 片側化）。`w>2^21` バグは #66 / PR #68 |
| VRAM プール 2冪断片化・予算強制（16K reserved 4.55 GB 対 requested 2.67 GB） | **#13** / **#27** | 順5a として次段の P0 候補 |
| 出力 D2H（S3 815.8 MB / 16K 1,156.4 MB、reject 含む全件転送）・残余 limb 圧縮 | **#17** + **#8** | 順5e として P0 候補 |
| 128bit `cof_wide_split` 低 SM 充填（~6 block）・WDDM 250ms 超過 | **#46** + **#17/#8** + **#5** | dispatch 分割＋ECM 共通表・状態引継 |
| `cof_coop`（S3 10.4%）片側短絡・`wide_strip_csr` 低 occupancy（7.4–12.9%） | **#6** + **#24** | 64bit 片側短絡・複数タイル横断バッチ |
| ホスト同期/launch 往復（Windows 空き 4.2–7.9%） | **#25** / **#3** | 順8据え置き（#14/#17 後に再判定） |

- `#54` の完了条件をすべて満たしたため、本 PR のマージで **#54 を Close** する。
