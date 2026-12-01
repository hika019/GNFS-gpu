# ADR-0002: Msieve後段の採用範囲と比較ゲート（#32・#42）

- 状態: **暫定判断。小規模の既定経路を維持、中規模の採否は保留**
- 日付: 2026-12-02 JST（試行開始は12月1日）
- 関連: #32 #42 #33 #35 #34、PR #50

## 判断

PR #50のMsieve CPU後段を、小規模で検証済みのDocker不要経路として維持する。
CADOは比較用の任意経路として残す。c130相当の同一relation・同一行列での全工程比較が
完了するまでは、#32・#42をCloseせず、中規模の採用確定やM2の容量保証は行わない。
自前GPU LAの実装を始める根拠となる性能差も、今回の小規模試験からは出さない。

## 比較方法

`bazel run //:postprocess_compare -- --relation-dir ... --poly-file ...
--output-dir ... --msieve-binary ... --threads 4` を使う。出力先は新しいディレクトリを指定する。

1. 確定済みシャードを既存の取り込み経路に通し、SQLiteの厳密な(a,b)キーで一意化する。
2. 数値順のcanonical入力のSHA-256を保存する。同じ一意relationをMsieveとCADOへ渡す。
   CADOはqmax=qminで追加のCPU収集を行わない。各後段が生成するfree relationは別に扱う。
3. MsieveとCADOでそれぞれfilter・LA・sqrtを実行し、因数の積=Nを独立に確認する。
   filter結果の行列は、各実装の方針やcharacterの組み込み時期が違うので一致を要求しない。
4. Msieveの保存済み縮約行列の全sparse/dense要素を読み、転置をCADOのbinary row形式と
   weight sidecarへ変換する。CADOではleft nullspaceを解く。行・列の置換や再filterはしない。
5. 両LAの依存ベクトルについて、変換前のMsieve行列でGF(2) syndrome=0と非零性を検証する。
   CADOの依存を独立した作業先のMsieve sqrtへ渡し、同じcycle mapで積=Nを確認する。
   求める依存ベクトルの本数・bit列そのものの一致は要求しない。

形式は取得済みr1136の`Readme.nfs`と`common/lanczos/lanczos_io.c`、比較イメージ内の
CADO BWCを確認した。CPU CIではdense境界0/1/31/32/33/64/65、破損入力、weight、
独立した小行列のsyndromeとrankを試験する。CADOの実行はDockerが必要な手動試験で、
CPU CIの依存には追加しない。BWCの試行は既定600秒で打ち切り、コンテナも停止する。

## 小規模の結果

入力 `1000000016000000063`、raw 12,153 / 一意12,043 / 重複110。
`validation/arch-through3/small-comparison.json`に入力・実行ファイル・イメージ・行列のhashと結果を残す。
Msieveは本家SVN r1136、CADOは`692ecb7e62f0f3bdab88ee44cc60b8ded0ea1a1b`。

| 項目 | Msieve | CADO |
|---|---:|---:|
| 同一relationによる因数の積=N | 成功 | 成功 |
| filter後の行列 | 2036×2236、nnz 45,720 | sparse 312×120、nnz 7,472（dense blockは別） |
| filter / LA / sqrt | 0.161 / 0.140 / 0.073秒 | JSONの工程別時間を参照 |
| LAのpeak working set | 約6.7 MiB | 未取得 |

同一2036×2236行列では、Msieveの非零依存62本（rank 62）、CADOの64本（rank 64）が
すべてsyndrome=0。CADO BWCは2.921秒、その依存を用いたMsieve sqrtは0.547秒で積=N。
これは1回の小規模試験で、CADOにはDocker起動・ファイル共有が含まれる。
GPU収集・他の試験も同時に動いており、性能優位性や再現性の分布を示す比較ではない。
別の過剰な小規模relation集合ではBWC prepがprojectionを繰り返したため停止した試行もある。

## c130相当の試行と残るゲート

所有者指定の30分上限で、新規入力・多項式選択・GPU収集・後段を試行する。
入力と多項式は`validation/arch-through3/`に固定し、結果と再実行手順は
`docs/MSIEVE-EVAL.md`の追記に残す。完走した工程だけを実測結果として扱う。

残るゲートは、十分なc130 relation集合での双方のfilter/LA/sqrt、同一行列の検証、
大きいLAの実中断からの再開、工程ごとの容量比較である。Linuxは所有者方針によりClose条件から外す。
ライセンス方針の決定は引き続き#43で保留する。

## M2への制約

- 入力1024bit以下、多項式次数3..8、素因子<2^48、|a|<2^63、0<b<2^64、行8191 bytes以下。
- relation IDはuint32で、free relation分の余裕も必要。容量を超えるデータはwrapperが拒否する。
- 前段の厳密dedupを行っても、Msieve自身のfilterの37/27bit座標キーによる**誤重複判定**は直らない。
  大座標のM2ではその評価・修正が必要で、入力を正確に保存したことだけでloss=0とは言えない。
- SQLiteのimport/dedup、ディスク量、LAのメモリ使用量は、大規模で別途測る。
- この比較ではCADOのBWを同一行列へ使った。Cognition GPU LAの比較は未実施。
