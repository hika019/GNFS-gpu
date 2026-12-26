# #42 Msieveブランチの評価（静的評価・第1段）

- 対象: `origin/Msieve`（`637d7f1`、2026-11-30）と master `8e91fab`
- 第1段はコードを読んだだけ。第2段（7章）で本家SVN r1136 をビルド時に取得してビルドし、小さな試験をした。Msieveのソースはこのリポジトリに含めない（#43の決定待ち）。性能比較はまだしていない。

## 1. ブランチの中身

| ファイル | 内容 |
|---|---|
| `MODULE.bazel` | `gmp 6.3.0.bcr.2`、`zlib 1.3.1.bcr.9` を追加。Msieveを `azet/msieve@c1e7422` のzipから `http_archive`（sha256固定）で取得。Windows用に `rules_cc_autoconf` へpatch |
| `third_party/msieve.BUILD.bazel` | Msieve本体（CPU版、CUDA無し）を `cc_binary` でビルド |
| `third_party/msieve_portability.patch` | 行バッファ300→8192バイト、標準出力の非バッファ化、filter/LA/sqrtだけを指定したときに小さいNでもNFSを使う（QSへ勝手に切り替えない） |
| `third_party/wincompat/pthread.h` | Windows用の最小pthread |
| `tools/msieve.py`（新規） | shardのgzip bundleをMsieveの入力に追記、filter（`-nc1`）→LA（`-nc2`）→sqrt（`-nc3`）を別プロセスで実行、LAは `-ncr` で再開、結果の因数の積=Nを確認 |
| `tools/finish.py`・`polyselect.py`・`gnfs.py`・`tune.py` | CADO（Docker）呼び出しをMsieveに **置き換え**（polyselectも `msieve -np`） |

## 2. masterとの差

- 分岐点 `dae54a4` の後、masterには14コミットある（`git rev-list --count dae54a4..master`）。
- **取り込み履歴**: masterはSQLite（`imports.sqlite3`）、ブランチは `imports.json` を前提にしている。そのままではマージできない。
- **CADOの扱い**: ブランチはCADOを削除して置き換えている。#23の方針（CADOは比較用の任意経路として残す）と合わせるには、CADO経路を残したままMsieveを既定にする形に作り直す必要がある。
- **大入力プロファイル**: masterの150桁超の設定はlpb 38/39（素因子が32bitを超える）。ブランチの `msieve.py` は (a,b) の範囲は確認するが、素因子の大きさは確認していない。

## 3. 取得元（2026-12-01 確認）

| リポジトリ | 中身 | 最終更新 |
|---|---|---|
| **本家: SourceForge SVN** `https://svn.code.sf.net/p/msieve/code/trunk` | 作者 jasonp_sf と brgladman が更新。Webページ（sourceforge.net）は自動取得を拒否（403）するが、SVNサーバーには直接アクセスできる | trunkの最終変更 **r1136（2026-11-21）**。リポジトリ全体のHEADは r1145 |
| `azet/msieve`（ブランチが使用中） | SourceForgeから **1回だけ取り込んだスナップショット**（1コミット、2013-10-04） | 2013-10 |
| `upiter/msieve` | SVN履歴を変換したもの（562コミット、2009-07〜2022-12）＋2023年のREADMEのMarkdown化 | コードは2022-12 |

本家trunkの最近の変更（SVN logより抜粋）:

| rev | 日付 | 内容 |
|---|---|---|
| r1136 | 2026-11-21 | merge stage1opt branch（多項式選択stage 1） |
| r1131 | 2026-11-19 | merge polysize branch |
| r1124 | 2026-11-16 | 次数6のroot sieveの不具合修正 |
| r1076 | 2026-04-23 | **NFS relationで b > 2^32 を許可** |
| r1056 | 2024-06-09 | NVIDIAアーキテクチャ対応の更新 |
| — | 2021-02-07 | 2^32を超える配列オフセットでのバッファオーバーフロー修正 |

- 本家は2026年も活発に開発されている（特に多項式選択）。`Changes` の未リリース版1.54には「16GBを超えるデータでのsingleton/clique除去の修正」「b > 2^32 の対応」がある。どちらも大規模入力（#33 #36）に直接関係する。
- `azet` 版にはこれらが入っていない。ブランチの `msieve.py` が課している「0 < b < 2^32」は古い版の制約。
- trunkの `Readme` も引き続き「public domain」と記載（確認済み）。
- **評価には本家SVNの特定revisionを固定する**。trunkは変化が速いので、HEADを追わない。
- Bazelでの取得方法 → 7章で (b) を実装した。当初の検討: `http_archive` はSVNを直接扱えない。候補は (a) 固定revisionのスナップショットを自前で作ってsha256で固定、(b) revision固定でSVNのWebDAVから取得するrepository_rule、(c) `svn export` を使うrule（svnクライアントが必要になるので避けたい）。(a) はコードの再配布にあたるので #43 の決定後。

## 4. ブランチが明示している制約

| 制約 | 値 | masterのデータとの関係 |
|---|---|---|
| 入力の大きさ | 1024bit以下 | RSA-2048級は対象外。M2の範囲を決めるときに明記が必要 |
| 多項式の次数 | 3〜8 | masterの既定（3/5/6/8）は範囲内 |
| 座標 | a は int64、0 < b < 2^32 | masterのshardは b>0 に正規化済み。大きいspecial-q・大きいタイルで b が2^32を超えないかは要試験 |
| 1行の長さ | 8191バイト以下（patch後） | 64bitの素因子を16進で多数並べる場合に要確認 |
| relation数 | 約2^32−2^28（ID が uint32） | M2の総raw件数の見積もりに入れる。#41の変更でraw件数（重複込み）が増える点に注意 |

## 5. 要試験の項目（#43の決定後）

1. Windows/LinuxでDocker無しのクリーンビルド（GMPを含む）。
2. 小規模E2E（`1000000016000000063` など）で、因数の積=Nの確認。
3. **32bitを超える大素因子**（lpb 33〜39）をMsieveのfilterが扱えるか。扱えない場合、150桁超の経路には別の後段（#33 #35）が必要。
4. c130相当: 同じrelation集合でCADOとMsieveのfilter結果（excess、行列サイズ、nnz）、LA時間、sqrt時間、peak RSS を比較（CADO側はDockerだが比較用なので可）。
5. 再開: filter完了後とLA途中（`-ncr`）で中断→再開し、同じ結果になるか。
6. 既存のGPU LA（Cognition）との同一行列比較は、行列形式の変換が必要なので、手段を先に調べる。

## 6. 現時点の判断

- Msieveは「別プロセスとして呼ぶ後段」としてはDocker不要化（#32）の最短経路の候補。ライセンス表記もパブリックドメインで、寛容型・コピーレフト型どちらのプロジェクトライセンスとも衝突しにくい（`docs/LICENSE-DECISION.md` の注意点を除く）。
- ただし採用・部分採用・見送りの決定は、上の試験（特に3と4）の後に行う。ADRは試験結果を入れて作る。
- #34（自前GPU LA）、#35（自前Lingen/sqrt）の新規実装は、この評価で不足が確認されるまで始めない。

## 7. 本家SVN r1136 のビルドと小さな試験（2026-12-01）

### 取得方法

- `tools/svn.bzl` の `svn_webdav_repository`（Starlarkだけ。svnクライアント・Python・curl は不要）。`MODULE.bazel` で `@msieve` を r1136 に固定している。
- 取得するファイルの一覧は `third_party/msieve/r1136.manifest`（114ファイル、`sha256  相対パス`）。ビルド時は一覧を正とし、各ファイルを `https://svn.code.sf.net/p/msieve/code/!svn/bc/1136/trunk/<file>` から並列にダウンロードしてsha256を照合する（不一致なら失敗）。ディレクトリの巡回はしない。
- 一覧は `tools/svn_manifest.py`（標準ライブラリのみ）でHTMLの一覧ページを巡回して作る。除外: `bin/`、`build.*`（Visual Studio）、`cub/`・`stage1_core_gpu/`・`stage1_sieve_gpu.c`（CUDA）、`zlib/`（BCRのzlibを使う）、`test_collision.c`、`CLAUDE.md`、`NOTES.md`。`aprcl/` はCPU版でも使うので含める。
- 取得時間（Windows、repository cache 無効）: 2.2〜2.5秒（bazel fetch 1回目は11秒。Bazel側の設定の読み直しを含む）。repository cache があれば0.3秒。
- 依存: BCR の `gmp 6.3.0.bcr.5`、`zlib 1.3.1.bcr.5`。以前の `rules_cc_autoconf` 用Windows patchは不要だった。ただし出力先のパスが長い（MAX_PATH超え）と `rules_cc_autoconf` が失敗した（`AC_C_RESTRICT` の結果ファイルを開けない）。既定の短い output base では問題なし。

### patch（`third_party/msieve/portability.patch`）

| ファイル | 内容 | r1136で必要か |
|---|---|---|
| `common/driver.c` | filter/LA/sqrt だけを指定したときは、Nの大きさによらずNFSを使う | 必要。r1136にも同じ判定はあるが、85bit以下は先に tinyqs へ分岐する |
| `include/common.h` | 1行のバッファ 300→8192バイト | 必要。こちらのrelationは全素因子を並べるので300を超えうる |
| `include/msieve.h` | 版表示を `"unknown"` → `"1136"` | Makefileは `-D` で渡すが、引用符付きの `-D` はWindowsのBazelで正しく渡らない（試したら `-h` で異常終了した） |

- 以前の「標準出力を非バッファにする」patchは、動作に必須ではないので入れていない。
- Windowsでは `common/thread.c` が `pthread.h` を使うので、自前の最小実装 `third_party/msieve/wincompat/pthread.h`（Win32 API）を使う。

### ビルドと試験（Windows 11、LLVM/MinGW、CPU版のみ）

- `bazel build //:msieve` 成功。新しい output base からの完全ビルド（LLVMツールチェーン・GMP・zlibを含む、ダウンロードは repository cache から）145秒。Msieve部分だけの再コンパイル約13秒。
- `//:msieve_smoke`（CPU CIに追加、6.7秒）: `-h` の版表示（`Msieve v. 1.54 (SVN 1136)`）、34桁の半素数をQSで分解して積=N、さらにネイティブCPU収集（`1000000016000000063`、43タイル、raw 42559／異なり 41261）を `-nc1`→`-nc2`→`-nc3` に通して `1000000007 * 1000000009` を得て積=Nを確認。Msieveの重複数（1298）はこちらの (a,b) 集合から計算した値と一致し、読み込みエラーは無かった。手元で10回繰り返して10回とも成功。
- **Linuxのビルドは試していない。** CIのLinuxで初めて試される。

### 32bitを超える大素因子と b > 2^32（r1136のソースで確認）

- **大素因子 > 2^32: 対応している（p < 2^48 まで）。**
  - 素因子は16進を `strtoull` で64bitとして読む（`gnfs/relation.c:175`、`:227`）。
  - p ≥ 2^32 の割り算はGMPで行う（`gnfs/relation.c:36-56`）。
  - 代数側の根は p ≥ 2^32 なら64bit演算で求める（`gnfs/relation.c:404-411`）。
  - イデアルは (p−1)/2 を 32+15 bit で持つ（`gnfs/gnfs.h:279-285`）ので p < 2^48。lpb 38/39 は範囲内。
  - p ≥ 2^32 の素数判定はしない（`gnfs/relation.c:177-181`）。こちらはC++側で検証済みなので問題ない。
- **b > 2^32: 読み込み・LA・sqrtは対応している。**
  - `relation_t` の b は `uint64`（`gnfs/gnfs.h:327-328`）、読み込みは `strtoull`（`gnfs/relation.c:107`）。`Changes:16` に「b > 2^32 を許可」とある。
- **ただし重複除去のキーが切り詰められている。**
  - `gnfs/filter/duplicate.c:121`（`uint32 b`）、`:150-153`、`:381-383`。キーは a の下位37bitと b の下位27bitだけで作り、第2段の厳密判定もこのキーで行う。
  - そのため、a が 2^37 以上、または b が 2^27 以上のとき、**異なるrelationを重複として捨てる可能性がある**（作者もコメント `:375-378` で認めている）。結果が誤るのではなく、relationが減るだけ。
  - RSA-129規模（a は約2^32、b は約2^22）では起きない。150桁超（大きいspecial-qとタイル）では起きうるので、使う前に件数を確認する。

### 未確認

- Linuxビルド、CUDA版、`-ncr`（LA再開）、c130規模でのCADOとの比較（5章の4）、lpb 33〜39 のrelationを実際に通す試験（上はソースを読んだ結果で、実行はしていない）。

## 8. M1 の後処理連携（Windows）

- `//:gnfs` の既定後処理を Msieve にした。実行ファイルは runfiles から解決し、`-z -nc1` / `-z -nc2` / `-z -nc3` を別プロセスで実行する。`-z` は事前の rho / ECM による別経路の分解を避ける。sqrt が約数だけを出した場合は N の正確な除算で補因数を求め、全因数の非自明性と積=Nを独立に確認する。
- CADO 専用の既存オプションを明示した場合だけ CADO を選ぶ。多項式を指定した既定経路は Docker を呼ばない。大入力の多項式選択は引き続き CADO を使う。
- `imports.sqlite3` の確定済み gzip バンドルを `msieve.sqlite3` に一度ずつ取り込む。キーは int64 の a と uint64 の b 全体で、b は固定長 BLOB に保存する。取り込みはバンドル単位のトランザクション、入力の公開は rename。filter 再実行時の数値順の出力は DB から生成し、元シャード・確定済みバンドルは再読しない。
- 実装の制限は `|a| < 2^63`、`0 < b < 2^64`、素因子 `< 2^48`、改行込み 8191 バイト以下。範囲外はエラー。Msieve が厳密 dedup 後にも重複を報告した場合も、内部の短縮キーによる損失の可能性をエラーにする。
- CPU 単体試験で、複数バンドル・複数回の取り込み、途中の強制終了と再開、数値順の出力、全幅のキー、範囲検査、結果の解析、LA の再開選択と入力変更時の無効化を確認した。
- 公開 CLI の CPU E2E は Docker のない PATH で追加収集・因数検証・prepare-only / filter-only の再開を確認した。GPU 収集も同じ入力と多項式で完走した。両方で不足判定3回、raw 12,153 / distinct 12,043 / duplicate 110。工程時間・RSS・行列の測定とコマンドは `TEST_RESULTS.txt` に記録した。
- Linux、CADO 参照経路の実行、実際の大きな LA を中断しての `-ncr`、大素因子や大きい b を含む実関係式の後処理、c130 比較は未確認。チェックポイントの形式検査と再開分岐の単体試験を、大規模 LA 再開の実証とはしない。

## 9. 同一入力・同一行列の比較とc130部分試行（2026-12-02 JST）

PR #50の後処理を今回のブランチへ取り込んだ。採用範囲は
`docs/adr/0002-msieve-postprocessing.md`に記録する。#32・#42は未完了のまま残す。

### 小規模の完走

`validation/arch-through3/small-comparison.json`に記録。N=`1000000016000000063`、
raw 12,153 / 一意12,043をMsieveとCADOへ同じ順序で渡し、双方のfilter/LA/sqrtで積=Nを確認。
Msieveの縮約行列2036×2236、nnz 45,720をCADOへ転置して渡す追加試験でも、
返された全非零依存が元の行列でsyndrome=0となり、同じcycle mapでsqrtが成功した。

### 130桁の30分枠

- 固定seed `GNFS-gpu/ARCH-PLAN/step2/20261201`。`tools/c130_fixture.py`で生成。
  65桁の異なるprobable primeを乗じた130桁入力で、Miller–Rabinのbase 2..65を確認した。
  素数性の証明はしていない。入力と選択済み多項式は`validation/arch-through3/c130-input.json`、
  `c130.poly`、選択metadataは`polyselect.json`。
- Windows / RTX 4090。B=6,000,000、lpb両側28、mfb両側56、k=2、8192×4096、
  q∈[25,000,6,000,000]、有限Brent予算131072・ECM 4曲線。多項式選択の上限300秒。
- GPU収集と後処理は同時進行。収集中の確定済み39,686シャードを固定した最初の比較集合は
  raw **7,852,971** / 一意 **4,932,360** / 重複 **2,920,611**。
  両後段へ渡したcanonical入力のhashは`c130-comparison.json`に残した。
- Msieve filter: **59.317秒**、子プロセスpeak working set **367,845,376 bytes**。
  free 99,049、厳密dedup後の追加重複dropはログ上0件、singleton除去後は85 relation / 0 ideal。
  追加1,000,000件を要求した。これは必要件数がちょうど100万という保証ではない。
- CADO: 同じ一意4,932,360件を受理。purge後 **60 relation / 23,030 ideal、excess −22,970**。
  関係式不足で停止。free relationやfilterの除去方針が違うため、Msieveの85件との一致は求めない。
  内部wallはfreerel 29.960秒、dup1 6.105秒、dup2 26.548秒、purge 5.986秒。
- prepare終了00:06:22.759からMsieve filter開始00:21:22.759まで**900秒**。
  この区間には前段の厳密SQLite取り込み、canonical出力・hash、CADO用gzip出力等が含まれ、
  個々の内訳は未分離。summaryの`dedup_seconds=7.0`はその後の再利用呼び出し分であり、
  最初の約493万件の取り込み時間として使ってはいけない。
- 収集はBazel出力とのファイルロックを避けるため一度停止し、outへコピーした同じバイナリで再開。
  再開分は00:25:59に21,000,559件を追加して正常終了した。全保存済み集合についての後段比較は
  30分枠では行っていない。最初の比較集合の結果と混同しない。

中規模のLA・sqrt・同一行列比較には到達していない。c130完走、M2の容量適合、
Msieveの性能優位性は主張しない。大きなLAの実中断再開とCognition GPU LA比較も残る。
ライセンスは#43で引き続き保留。Linuxの確認は所有者方針によりClose条件から外す。

### 再実行

入力だけの再生成（出力ファイルは新規）:

```powershell
bazel run //:c130_fixture -- --out C:/absolute/path/c130-input.json
```

固定済み多項式での収集は、上記パラメータを`//:gnfs`の`--sieve-only`へ渡す。
部分試行なので必ず`--tiles`または`--relations-target`で停止条件を指定する。
再開時は同じrelation-dir・同じ設定を使用する。

```powershell
bazel build //:msieve //:postprocess_compare
bazel run //:postprocess_compare -- --relation-dir C:/absolute/path/rels --poly-file C:/absolute/path/c130.poly --output-dir C:/absolute/path/new-comparison --msieve-binary C:/absolute/path/msieve.exe --threads 8 --cado-timeout 600
```

`--msieve-binary`にはBazelでビルドした`@msieve//:msieve`の実行ファイルを指定する。
比較はexit 0を全工程成功、exit 2を関係式不足とする。その他の例外でも
`comparison.json`に`complete=false`とエラーを保存する。大量のrelationやDBはGitへ追加せず、
metadataとfilterログだけを`validation/arch-through3/`へ保存した。CADOのRSSと取り込み工程のRSS内訳は未測定。


## 10. c130 フル完走比較・同一行列 3 方式検証・実大規模 LA 中断再開（2026-12-26 JST）

9 章の c130 同一入力・同一多項式（`validation/arch-through3/c130.poly`）について、最新ネイティブ収集器（PR #95 反映済み）で `q <= 6,000,000` まで追加収集（+203,499 タイル / +15,000,433 raw、11m10s・22,389 rels/s、ピーク VRAM 433.7 MB、ピーク RSS 178.2 MB）を行い、累計 **38,728,355 raw / 20,198,567 unique** 関係式で Msieve・CADO・Cognition の全工程比較を完走した。

### 結果サマリー（証跡: `validation/arch-through3/c130-comparison-full.json`, `c130-la-resume.json`）

1. **Msieve（Docker 不要ネイティブ、16 スレッド）**:
   - Filter `-nc1`: **256.4 s** / Peak RSS **729.0 MB**（`msieve_duplicates = 0`、128-bit 座標キー修正後）→ 行列 `940,687 × 940,914`（nnz `87,746,191`, fill-in 比 0.817）。
   - LA `-nc2`: **573.1 s** / Peak RSS **458.9 MB** → 独立 `Av = 0` 検証 PASS（`rank = 30`）。
   - Sqrt `-nc3`: **164.2 s** / Peak RSS **242.0 MB** → `72534732491737853830050416469636886347858876021791201305812952577 × 78214124846612144770724876070570519548401039939509385248782516743 == N`。
2. **CADO-NFS（Docker CPU 16 スレッド、同一 20,198,567 unique）**:
   - Filter（makefb〜replay）198.1 s → 行列 `868,928 × 868,736`（sparse nnz `96.93M` + dense `10.91M`）、BWC 1,380.5 s、chars+sqrt 64.9 s、全体 **1,702.9 s** / Peak RSS **1,931.7 MB**、同一素因数で `prod == N`。
3. **同一縮約行列（`940,735 × 940,914`, nnz `107.36M`）3 方式比較**:
   - Msieve LA (`n=3`): 中央値 **518.3 s** `[517.8, 522.6]` / Peak RSS **432.6 MB**（`syndrome_zero = true, rank = 30`）
   - CADO BWC (`n=3`): 中央値 **1,237.0 s** `[1,236.6, 1,241.3]` / Peak RSS **1,422.8 MB**（`syndrome_zero = true, rank = 64`、Msieve sqrt 492.4 s で `prod == N`）
   - Cognition GPU BWC (`n=1`, RTX 4090): **151.2 s** / Peak RSS **1,373.4 MB**（`syndrome_zero = true, rank = 64`、Msieve sqrt 328.3 s で `prod == N`）
4. **実大規模 LA 中断→`-ncr` 再開**:
   - c130 行列を `iter = 3,164 (dim = 200,059)`（113.0 s）で中断し `job.dat.chk`（35.9 MiB）を生成、バイナリフレーミング＋マニフェスト検証後に `-ncr` で再開。ロスト反復 **0**、再開後 407.0 s（合計 **520.0 s**, オーバヘッド **+0.33%**）、独立 `Av = 0` および `-nc3` で `prod == N` を確認。
5. **大座標・`lpb > 32`・非モニック平方根の自動回帰固定**:
   - `//:msieve_coordinate_filter` で 37/27-bit 衝突ペア・`b >= 2^32`・`b >= 2^63`・`lpb 34..44` 素因子を実 Msieve `-nc1` で検証。
   - `//:la_backend_unit` で同一実 GNFS 行列の `NativeGaussOracle` vs `MsieveLanczosBackend`、非モニック（`c3=3, Y1=2`）での `X^2 ≡ Y^2 (mod N)` 独立検証、および実 `-nc2` 中断→`-ncr` 再開を CPU CI へ組み込み済み。

上記により #42・#32・#33・#35・#29 の受入条件を満たしたため、`docs/adr/0002-msieve-postprocessing.md` を正式採用として確定した（#43 ライセンスは引き続き保留）。
