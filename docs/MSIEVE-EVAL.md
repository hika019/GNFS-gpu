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
- Bazelでの取得方法は要検討。`http_archive` はSVNを直接扱えない。候補は (a) 固定revisionのスナップショットを自前で作ってsha256で固定、(b) revision固定でSVNのWebDAVから取得するrepository_rule、(c) `svn export` を使うrule（svnクライアントが必要になるので避けたい）。(a) はコードの再配布にあたるので #43 の決定後。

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
