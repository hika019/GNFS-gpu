# #42 Msieveブランチの評価（静的評価・第1段）

- 対象: `origin/Msieve`（`637d7f1`、2026-11-30）と master `8e91fab`
- 今回はコードを読んだだけです。**ビルド・実行・性能比較はしていません。** #43でライセンス方針が決まるまで、外部コードの取得・ビルドは保留します。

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

## 3. 取得元（2026-12-01 GitHub APIで確認）

| リポジトリ | 中身 | 最終更新 |
|---|---|---|
| 公式: SourceForge `msieve` のSVN | 作者（jasonp_sf）と brgladman が更新している本家 | 自動取得が拒否され（HTTP 403）未確認 |
| `azet/msieve`（ブランチが使用中） | SourceForgeから **1回だけ取り込んだスナップショット**（1コミット、2013-10-04） | 2013-10 |
| `upiter/msieve` | SVN履歴を変換したもの（562コミット、2009-07〜2022-12）＋2023年のREADMEのMarkdown化 | コードは2022-12（CUDA 12.0対応） |

- `azet` 版には2014年以降の修正が入っていない。たとえば 2021-02-07「fix buffer overflows caused by array offsets exceeding 2^32」は大規模入力に直接関係する。
- 評価には **SourceForgeの特定のSVN revision** を固定するのが本筋。`upiter` を使う場合は、そのrevisionと内容が一致することを確認してから固定する。
- `upiter` 版にはCUDA版のソース（`cub`、`aprcl` 等）も含まれる。同梱物のライセンスは `docs/LICENSE-DECISION.md` の注意点と同じく未確認。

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
