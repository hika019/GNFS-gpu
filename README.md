# GNFS CUDA / NVRTC

実験的な GPU GNFS。入口は `//:gnfs` に統一。通常実行は因子取得まで進み、小規模入力はネイティブ、大きな入力と `--relation-dir` を指定したジョブは GPU 収集と CADO-NFS の filter・Block Wiedemann・平方根を使う。`--sieve-only` を明示した場合だけ関係式の保存で止まる。`//:finish` は `//:gnfs` と同じ引数・同じ動作の互換名。小規模入力で GPU 追加収集を含む完走を実証したが、RSA-129 の再計算による完走は未実証。

## このブランチ: 旧タイル方式の大入力対応

`codex/native-tiles-large-input` はCognition収集へ切り替える前の `8e413ed` から分岐した。GPUふるい・タイルの定義・プロセス内のGPUパイプラインを維持し、素因子の保存・受け渡し・検証をuint64へ拡張した。収集にCognitionのglasやタイルごとのDocker起動は使わない。CADOによる多項式選択・後処理には既存のDocker環境を使う。

補因子上限 `--mfb0/--mfb1` の既定値は入力サイズによらず両側128bit。実効上限は各側の `min(2^mfb-1, lp^k)` とし、RSA100・129のような2大素因子設定では不要な128bit候補を増やさない。スコアの閾値・CPU並列化・初回収集目標・CADOへの引き渡しにも実効上限を使う。150桁超の新規ジョブではCADOの桁数別パラメータからside別の `--lpb0/--lpb1` を取得し、MFBは128を使う。因子基底と格子の既定サイズは従来の38M・16384×8192を維持する。明示設定が優先される。LPBは最大63、MFBは最大128、因子基底・special-qは引き続きuint32。既存ジョブの再開では保存済み設定を復元する。

65～128bitの補因子も既定でGPUのMontgomery算術・ECM・Brentで処理する。128bit上端までの桁上がりを保持し、64bit積の上位語にはCUDAの `__umul64hi` を使う。両側の分類・軽量探索を先に行い、残った側だけに曲線・写像を並列化した本探索を行う。軽量探索で未解決の候補は本探索へ引き継ぐ。新規ジョブは追加オプションなしでMFB128を使い、明示した `--mfb0/--mfb1` で狭めることもできる。残余長に応じて64bit／128bitのGPU経路を選ぶため、小入力を常に128bit算術で処理するわけではない。CPU参照との比較用に `GNFS_GPU_WIDE_COFACTOR=0` を指定可能。ECM/Brentは予算付き探索であり、全適合関係式の回収は保証しない。大きな残余のprobable-prime判定は棄却の効率化だけに使い、出力する全素因子はuint64の決定的素数判定と両ノルムの積で検証する。

大入力の新しい保存先は `<relation-dir>/native-large`、作業先は `<relation-dir>.work/native-large`。古い31bitデータやCognitionデータと混ぜず、保存済み多項式は再利用する。新形式GNFS031にはside別の上限も保存し、再開時に復元してCADOへ同じ値を渡す。取り込み済みファイルの再検査省略と原子的なシャード公開は維持する。

wideプロファイルの必要件数は未較正なので、LP上限から273億件という初回目標を外挿しない。最初に256タイル（`--tiles`で変更、`--max-tiles`を上限に適用）を収集してfilteringし、不足したら同じタイル数ずつ追加する。RSA100等の従来プロファイルは従来の0.83倍の件数目安を維持する。

RTX4090で同じ280桁・同じ多項式の先頭3タイルを比較し、CPU版とGPU128bit版の双方で同じ2件（最大39bitの素因子）を回収・独立検証した。同じside別制限・NVRTCキャッシュありで、内部wallはCPU補因子版28.68秒、GPU版22.40秒（約22%短縮）。GPU版のCPU補因子処理は0件、ホスト検証・保存は合計0.0074秒。因子基底作成は別途約7.7秒。1回ずつ・3タイルの比較であり、Cognitionより高速という結果でも、280桁の因数分解完了でもない。ログと証明書比較は `out/native-cpu128-reference.log`, `out/native-gpu128-staged.log`, `out/gpu128-proof.json`。

```sh
bazel test //:native_wide_e2e --test_output=errors
```

このテストは同じタイルで旧31bit/62bit設定が落とす既知の128bit・4素因子の関係式をCPU/GPU双方で回収し、素因子積・素数性・再開を確認する。GPU実行でCPU補因子処理が0件であることも確認する。`bazel test //:gpu128_unit` はGPU演算10,080例をBoostと比較し、65～128bitの既知因数をECM・Brentの両方で回収する。

## 性能と収率

RTX 4090 / Windows 11 / 20 スレッドでの実測。比較相手は同一マシン上の Docker 内 CADO-NFS `las`（git master, 20 スレッド）。

| RSA-129, CADO 多項式 `polys/rsa129.poly`, lim=6M, lpb=28, mfb=56, I=13, q∈[1000000,1003000]（220 special-q） | Relation | 時間 |
|---|---|---|
| CADO `las` | 31980 | 18.6 s |
| 本実装 | 32460 | 4.6 s（NVRTC コンパイルを含む起動から終了まで） |

`tools/cado_compare.py` による集合比較で、CADO の Relation のうち本実装の探索領域内にあるもの 30749 件中 30744 件を一致して検出（取りこぼし 5 件）。差分の残りは special-q 格子基底の向きと CADO の J 自動調整による領域形状の違い。同じ設定で 800 タイルを連続実行すると 118192 Relation / 12.8 s（約 9200 Relation/s）、SM 使用率は約 85%。

内部の base-m 多項式は CADO polyselect に比べ、RSA-129 で special-q あたり約 170 分の 1 の Relation しか得られない。200 bit を超える新規の通常ジョブで `--poly-file` を省略すると、Docker 内の CADO size optimization と root optimization を実行し、Murphy E で候補を選ぶ。既知の良い多項式があれば `--poly-file` で指定する。

## ビルド

Windows x64 / Linux x64 / Linux ARM64 を想定。Bazelisk（Bazel 8.5.0）と NVIDIA ドライバを用意する。LLVM/MinGW-w64、Linux sysroot、Boost、Python、NVRTC 13.0.2 は Bzlmod / repository_rule で取得する。MSVC、nvcc、システムの CUDA Toolkit は不要。

```sh
bazel test //:unit //:wide_unit //:advanced_unit //:cpu_e2e //:scale_cpu //:advanced_cpu //:nvrtc_smoke --test_output=all
bazel build //:gnfs
bazel test //:gpu_e2e //:scale_gpu //:advanced_gpu --test_output=all
```

`scale_cpu` と `scale_gpu` は同じソースから `.pyc` を生成するため、同一の `bazel test` 呼び出しには含めない。

CPU のみで実行する場合は `bazel run //:gnfs -- 100160063 --cpu`。GPU は `bazel run //:gnfs -- 100160063`。GPU はデバイスの Compute Capability を実行時に検出する。`--config=ada` 等は互換用の別名。

`.bazelignore` で `out`・`rels`・`rels.work` を再帰的なターゲット探索から除外する。生成物や検証用Bazel出力内の別リポジトリをプロジェクトのパッケージとして探索しないための設定。VS CodeのBazel拡張による問い合わせとビルドの競合は、ワークスペース設定 `bazel.commandLine.queriesShareServer: false` で分離できる。生成ディレクトリは `files.watcherExclude` でも除外する。

## RSA-129 の実行例

```sh
bazel run //:gnfs -- 114381625757888867669235779976146612010218296721242362562561842935706935245733897830597123563958705058989075147599290026879543541 \
  --poly-file /absolute/path/polys/rsa129.poly --relation-dir /absolute/path/rels --tiles 2000
```

200 bit を超える入力では、CADO-NFS のパラメータファイル（lim0, lpb0, I, qmin）を基準に既定値を選ぶ。130桁までの行のq開始値は、RSA-129のGPU実測により25000へ変更した（B=6M, lp=2^28, 8192×4096）。明示した引数が優先される。これは各入力に対する最適値の保証ではない。

### 保存済み Relation から因子まで進める

大規模な後処理には Docker と NVIDIA GPU を渡せる実行環境が必要。既定は後述の `tools/cado-gpu/Dockerfile` から構築する `cado-nfs-cognition`。CPU後処理を選ぶ場合は従来の `cado-nfs-local` を構築し、`--cado-backend cpu` を指定する。新規収集と再開は同じコマンドを使う。`--work-dir` と `--gpu-binary` の指定は不要。新規・再開とも、最初の filtering 前に関係式の目安まで収集し、その後の不足分も GPU で追加する。Windows の例:

```powershell
bazel run //:gnfs -- 114381625757888867669235779976146612010218296721242362562561842935706935245733897830597123563958705058989075147599290026879543541 --poly-file C:/Users/hikar/develop/GNFS-gpu/polys/rsa129.poly --relation-dir C:/Users/hikar/develop/GNFS-gpu/rels --tiles 2000
```

再開時の収集パラメータは `manifest.txt` から復元し、指定した N・多項式と照合する。64bit以内の補因子を使う通常モードではまず `ceil(0.83 × 0.81 × 2 × lp / ln(lp))` 件の raw reports を目安にまとめて収集し、その後 filtering を試す。この目安は十分な独立関係式があることを保証しない。初回の停止はタイルの収率予測ではなく実際の保存件数で決める。`--tiles` は filtering 後に不足した場合の1回の追加タイル数（既定 10000）。`--tiles 0` も無制限の完走モードとして扱う。全体の探索上限を設けたい場合は `--max-tiles`（既存分を含む、既定 0 = 無制限）を使う。`--sieve-only` モードでは従来どおり `--tiles` は累計のタイル上限で、0 は無制限。任意の保存件数で止める場合は `--relations-target N` を指定する（今回の実行で新しく保存した raw reports を数え、タイル完了単位で停止する。GPU のパイプラインでは同時処理数（`--gpu-inflight`）分の処理が先行する）。目安まで集めた後の不足判定は CADO filtering で行うため、固定の 3000 万件を必要数とはしない。保存前にC++が全証明書（座標の primitive 条件、両ノルムの素因子積、uint64 素因子の素数性）を厳密検証する。Pythonの取り込みは形式・ヘッダ・末尾件数を確認し、128シャードずつ不変のgzipバンドルにまとめる。取り込み済みの元シャードは通常の再開では開かず、確定済み gzip バンドルを再利用する。Windowsの一時的なファイルロックによる更新失敗（WinError 5/32/33）は最大5秒再試行する。更新が失敗しても直前の取り込み履歴を保持し、同じコマンドで未確定分から再開できる。`--recheck-imported` を指定した場合だけ元シャードの SHA-256 を再確認する。新規シャードの数学的な再検証は既定で省き、外部データ・監査用の `--verify-relations` 指定時だけ行う。全 Relation を RAM に保持しない。

後処理の保存先は既定で `<relation-dir>.work`（例: `rels.work`）。必要な場合だけ `--work-dir` で変更する。`--relation-dir` 自体も、大きな入力では省略時に `out/gnfs-<入力のハッシュ>/relations` を選ぶ。`--cpu` は初回収集と不足分の補完を CPU で行う。`--filter-only` は既存データの後処理だけを試し、足りなければ exit 1。`--prepare-only` は検証と取込ファイルの準備だけを行う。最終因子がすべて非自明で積が N に一致した場合だけ `factor ...` と `factors.json` を出力する。`filtering.json` に一意な件数、purge 後の行・ideal 数と excess、`finish.log` に直近の CADO ログを保存する。中断後は同じコマンドで再開する。仕上げ処理の二重起動はOSのロックで防ぐ。`.finish.guard` は終了後も残すため、削除しない。診断用の `finish.lock` は通常終了時に削除する。強制終了で残った新形式の記録は、次回起動で子プロセス・CADOコンテナが終了済みと確認できれば自動復旧する。生存中の子プロセス、稼働中コンテナ、起動途中で状態が不明な場合は復旧を止める。旧形式のPIDだけのロックは、関連プロセス・コンテナの停止確認後に一度だけ手動削除する。同じ work-dir / relation-dir の同時利用は非対応。

後処理連携の実機試験:

```sh
bazel test //:finish_unit --test_output=errors
bazel test //:finish_e2e --test_output=errors
bazel test //:cognition_e2e --test_output=errors
```

### Cognition の GPU 線形代数

[Cognition の公開 CADO-NFS](https://github.com/cognition-research/cado-nfs-public/tree/b5ca9c4fd3e331edc8978f93830f8de1e8dda70c) を上記コミットに固定してビルドする。Krylov は `gkrylov`、Mksol は `gmksol` を使う。Lingenは下記の選択設定に従い、filtering・characters・平方根はCPUで処理する。実行に失敗した場合はエラーにし、別のソルバーへ自動では切り替えない。

```sh
docker build --build-arg CUDA_ARCH=89 --build-arg JOBS=8 -t cado-nfs-cognition tools/cado-gpu
docker run --rm --gpus all cado-nfs-cognition cognition-info
```

`CUDA_ARCH=89` はRTX4090向けの既定値。別の世代では実機に合わせて変更する（例: Hopperは90、Blackwellの対応機種は120）。選んだアーキテクチャの実行コードとPTXを含める。CUDA Toolkit / OpenMPI / NCCLはイメージ内に入り、ホストのWindows・Linuxへ個別インストールする必要はない。LinuxホストではNVIDIA Container Toolkit、WindowsではGPUを利用できるDocker Desktop / WSL2が必要。

通常の `//:gnfs` / `//:finish` はこのバックエンドを選ぶ。単一ノードの複数GPUは `--cado-gpus all`（既定）または `--cado-gpus 0,1` で指定する。MPIは1ランクとし、その中で行列の行を複数GPUへ分配する。NVLink SHARPに依存するNVLS pluginは使わない。

`--cado-lingen auto` が既定で、SM 9.0未満ではCPUの `lingen_b64`、SM 9.0以上ではCUDAの `glingen` を選ぶ。RTX4090ではGPU Lingenが小入力でも30秒以内に完了しなかったため、Adaの既定には採用していない。`--cado-lingen cpu` / `gpu` で明示変更できる。SM 9.0以上の実機検証は未実施。CUDA Lingenを選んでも全GPU間のP2Pが使えない場合は、Lingenだけ1 GPUへ制限することをログに表示する。Krylov / Mksol は選択した複数GPUを維持する。

単一GPUではベクトルの元データを直接読むため複製が0件になる。この有効な状態でMksolが停止する上流の条件を `tools/cado-gpu/single-gpu-combine.patch` で修正した。データ世代の一致と読み取り範囲の検査は維持している。イメージは固定コミットにこのパッチを適用したもの。

複数ノード向けには `--cado-mpi 2x1 --cado-hosts node-a,node-b` のように1ランクにつき異なるホストを指定でき、NCCL通信を選ぶ。ただし、これはMPIの起動パラメータであり、クラスターを自動構築する機能ではない。各ノードで同じイメージ内のパスとGPU環境、共有 `/work`、OpenMPIのSSH接続と通信経路を用意する必要がある。中断したリモートランクの停止を確認できない場合、次回の自動ロック復旧を止める。

CPU版の `cado/` とGPU版の `cado-cognition/` は分ける。元の関係式と取り込みバンドルは共通で、CPUの完了チェックポイントからGPUを実行済みと誤判定することを防ぐ。バックエンド変更時はfilteringから再計算するため、完了済み行列だけを試す場合は下記の専用コマンドを使う。入力は読み取り専用でマウントし、新しい出力先を必須にする。

```sh
bazel run //:cado_matrix -- --work-dir /absolute/path/rels.work --output-dir /absolute/path/out/gpu-matrix-trial
```

`cado_matrix` は保存済みCPU版 `cado/gnfs.sparse.bin` と同じジョブの多項式・dense block・purged relations・index・parameter snapshotを使い、GPU線形代数からcharacters・平方根まで実行する。得られた因子の積をNと照合し、`factors.json`、段階別の `timings.json` と時刻付き `finish.log` を出力する。既存の出力先は上書きしない。

2026-12-01、Windows / Docker Linux / RTX4090 1枚でRSA130の保存行列（1,019,619行、1,019,427列、113,896,087非ゼロ要素）を解き直し、characters・平方根を経て因子の積がNと一致した。GPU版はLingenをCPUで処理。前回CPU計算と今回GPU計算の各1回の比較は下記。行列は同じだが、CPU版は20スレッド・interval=3000、GPU版は1 MPIランク・interval=1024で、乱数シードや反復数も異なる。カーネルだけの厳密な比較や、全因数分解の所要時間の比較ではない。

|区間|前回CPU|Cognition / RTX4090|
|---|---:|---:|
|Krylov|964.42秒|61.13秒|
|Lingen|64.46秒|32.19秒（CPU）|
|Mksol|506.91秒|34.42秒|
|線形代数全体（準備・検証・保存を含む）|1734.4秒|213.34秒|

線形代数は約8.1倍。今回の各段階の測定時間の合計は330.57秒で、filtering以前は含まない。平方根は依存関係0・1では非自明な因子が得られず、2で成功した。検証ツールのdense行数ファイルのリンク漏れを直してcharactersから再開したため、330.57秒は中断を含まない連続実経過時間ではない。GPU線形代数の213.34秒は連続計測。測定ログは `out/cognition-rsa130-3/`、詳細は `TEST_RESULTS.txt`。複数GPU・複数ノード・Linuxホストでの実機検証は未実施。

2026-11-30 の検証では、60 bit 入力の 6694 raw reports では不足と判定され、GPU 10 タイルの追加後、26970 raw / 26879 unique reports から `1000000007 * 1000000009` を取得。RSA-129 の保存済み 371734 raw reports は 368592 unique、121650 free relations を加えた purge 後は 7 行 / 1325 ideals / excess -1318 であり、まだ不足していた。この値から完走に必要な raw 件数は推定できない。

## 速度と収率の調整（2026-11-30）

因子基底は素数区間ごとに並列生成し、結合後の根の順序を維持する。GPU は法が 64 以下の小さい合同式を warp 全体で加算する。候補判定の倍精度ノルム評価は homogeneous Horner に変更した。厳密なノルム判定・因子証明書の検査は従来どおり行う。

RTX 4090 / Windows / 20 CPU threads、RSA-129 の同じ多項式、B=6M、lp=2^28、8192×4096、220 タイル。3 回の中央値、NVRTC/CUBIN を暖機済み、`GNFS_PROFILE` 無効。次の起動から終了までの時間は Bazel 自体の起動を含まない。

|条件|一意な Relation|準備|篩区間|起動から終了|一意な Relation / 篩秒|
|---|---:|---:|---:|---:|---:|
|変更前、q≥750000|35307|8.053 s|9.041 s|17.178 s|3905|
|変更後、同じ領域|35307|0.996 s|8.322 s|9.397 s|4243|
|変更後、q≥250000 の最初の220タイル|51826|0.984 s|8.542 s|9.595 s|6067|

同一領域の変更前後で raw 35335 件と関係式の SHA-256 が一致した。q の変更は別領域の比較であり、同じ関係式集合の比較ではない。B 以下の素因子だけから成る関係式は q≥750000 のサンプルで 341 件、q≥250000 で 521 件。これは品質の診断値であり、必要総件数や全工程の完走時間の保証ではない。lp=2^27 / 2^26 への縮小も実測したが、収率が落ち、サンプルの CADO purge でも十分な行列が残らなかったため既定値は変更していない。

既存ジョブの収集パラメータは manifest から復元する。q の開始を変える場合は、新しい `--relation-dir` を使うこと（既存シャードの q と tile ID の対応が変わるため）。上の比較に続く追加探索で、新規収集のq開始の既定値を25000へ更新した。

自分の入力で再計測するには `//:tune` を使う。N と設定を参照ジョブの manifest から復元し、参照データを変更せず別ディレクトリに収集する。

```powershell
bazel build //:gnfs
bazel run //:tune -- --binary C:/Users/hikar/develop/GNFS-gpu/bazel-bin/gnfs.exe --poly-file C:/Users/hikar/develop/GNFS-gpu/polys/rsa129.poly --reference-dir C:/Users/hikar/develop/GNFS-gpu/rels --work-dir C:/Users/hikar/develop/GNFS-gpu/out/new-tuning --tiles 220 --repeat 3 --q-min 250000 --lp-values 268435456 134217728 67108864
```

`--baseline-binary` で旧バイナリを指定すると、同じ領域の内容一致も検査する。`--filter` を付けると CADO の実際の purge 結果を記録する（Docker が必要）。`measurements.json` に各実行、`summary.json` に中央値を保存する。large-prime の統計は重複座標と偶数乗を除き、代数側では素数と根の組を別の列として数える。singleton の比率は **cascade purge 前** の診断値であり、CADO の excess の代用ではない。再測定には新しい work-dir を指定する。

### 多項式と低いq範囲の追加比較

同じRSA-129について、約19,700件のサイズ候補から上位8件と既存多項式を CADO root optimization に渡した。lp=2^28、area=8192×4096×250000 の同条件で、既存の Murphy E は1.728e-6、新候補の最高値は1.706e-6。新候補の上位2件もGPU実測で既存の収集速度を超えなかったため、`polys/rsa129.poly` は変更していない。これは探索した候補内での比較であり、大域的な最適性を示さない。

採用したq開始値25000に合わせたarea=8192×4096×25000でも再最適化した。9候補の最高値は既存と同じ係数の4.608e-6、別の係数の最高値は4.548e-6であり、多項式を維持した。異なるarea同士のMurphy Eは直接比較しない。

続いてq開始値25000 / 50000 / 125000 / 250000 / 500000 / 750000を比較した。220タイル・3回の中央値では、750000の一意な関係式4159件/秒に対し25000は8845件/秒だった。最良だった25000と従来の750000を、2,000タイルへ広げて確認した結果が次の表。B=6M、lp=2^28、同じ多項式・バイナリ・8192×4096、CUBIN暖機済み、各1回。時間は篩・ホスト検証・ファイル保存の区間で、因子基底準備とBazel起動を含まない。

|q開始|raw|一意な関係式|篩区間|一意な関係式/秒|B-smooth/秒|
|---:|---:|---:|---:|---:|---:|
|750000|323399|321027|74.438 s|4313|41.24|
|25000（新既定値）|729135|649722|83.167 s|7812|89.05|

一意な関係式/秒は1.81倍、追加のlarge primeを含まない B-smooth 関係式/秒は2.16倍。低いq範囲の重複率は約10.89%（従来約0.73%）であり、重複を除いた速度で比較した。B-smoothの件数は3070→7406。異なる探索領域の収率比較であり、カーネル単体の高速化ではない。必要な総関係式数・最終行列の大きさ・RSA-129全体の完走時間は未確認。qが進むと収率も変わるため、この倍率を全収集期間に適用できない。

Bを3M / 12Mに変える試験も行った。12MではB-smooth/秒は増えたが、一意な関係式/秒は6Mより低下し、因子基底の列数も増えるため採用しなかった。多項式選択の記録は `out/quality/selection/`、反復比較は `out/quality/gpu/` と `out/quality/lowq/` に保存する。採用した2,000タイルは `rels/`、従来の3,741,654 raw reportsと後処理状態は `rels-before-quality-20261130/` と `rels-before-quality-20261130.work/` に退避した。

## 多項式と入力

N は十進任意精度整数。`--degree` は 3 以上。200 bit 以下の既定値は小さな入力向けのヒューリスティック。B/q を省略すると special-q を `[qmin, lp]` の範囲で走査する（qmin は上記の表、表外では `max(2,B/2)`）。`--auto-q` は B を指定した場合にも有効。`--q 0` は通常格子。

通常モードの大入力では、`--poly-seconds`（既定300秒）を size optimization に40%、root optimization に60%割り当てる。CADO のサイズ別パラメータを参照し、サイズ評価の上位8候補を root optimization に渡す。外部の `timeout` で探索時間を制限し、完了済みの候補から選択する。共通根の合同式・primitive 条件を Python とネイティブ側で検査し、ネイティブの inert prime witness が得られる候補を使用する。時間が短く有効候補がなければエラーにする。探索予算に Docker 起動・ログ解析・検証の時間は含まない。候補・スコア・CADO revision・入力設定・ログのハッシュは `<work-dir>/polyselect/selection.json` に保存し、再開時は選んだ多項式を使う。Murphy E は期待収率の指標であり、GPU速度や最少の必要関係式数を保証しない。

`--sieve-only`、`--plan`、明示的な `--poly` とネイティブの入口では従来の内部選択を使う。大入力に対し balanced base-m 候補を生成し、係数のサイズと小素数の affine root count からなる近似スコアで順位付けする。`--poly-keep` は評価する既約性証人付き候補数、`--poly-attempts` と `--poly-primes` は内部探索予算。内部の評価は Murphy E ではない。raw 収集と計画表示では良い `--poly-file` を指定する。

CADO-NFS の classic `n:`, `Y0:`, `Y1:`, `c0:` ... `cd:`, `skew:` ファイルを読み込める。`--poly-file` で指定し、共通根の合同式と primitive polynomial を検証する。`poly0`/`poly1` 形式は未対応。スキューは最も近い 2 の冪へ丸め、special-q 格子の Gauss reduction に利用する。`--write-poly` で内部選択多項式を同形式で保存する。ファイル指定には絶対パスを推奨（Bazel run の作業ディレクトリ対策）。`polys/rsa129.poly` は CADO polyselect（params.c130 既定値, 801 s）の出力。

```sh
bazel run //:gnfs -- 100160063 --plan --write-poly /absolute/path/job.poly
bazel run //:gnfs -- 100160063 --poly-file /absolute/path/job.poly --audit
```

非モニック f の leading coefficient を C として、平方根処理は β=Cα、H(T)=C^(d-1) f(T/C) のモニックモデルを使う。合理側 g=Y1 a+Y0 b に対し、依存集合の個数を偶数にする列を追加し、平方根に (C/Y1)^(count/2) mod N の補正を適用する。偶数次数を含む有限体 Tonelli–Shanks と p-adic lifting の後で、厳密な平方および平方合同・GCD を検証する。

ネイティブの平方根は inert prime witness が得られる多項式に限定される。leading coefficient と交わる代数側 norm または b、分岐素数に関する関係式は保守的に除外する。一般の素イデアル分解を実装したわけではない。raw export はこの内部制限を適用せず、両ノルムの完全な因数分解を証明書として出力する。

## ふるいの構成

- **格子**: special-q ごとにスキュー付き Gauss reduction した基底で、i∈[−w/2, w/2)、j∈[1, h] の点を走査する。(a,b) と (−a,−b) は同一 Relation なので b<0 の点も扱い、検証時に b>0 へ正規化する。
- **因子基底**: 根を法（素数冪）順に並べて GPU に常駐させ、タイルごとの Entry（格子への引き戻し）は GPU で生成する。CPU 参照と同じ関数を使う。
- **ふるい（スコア）**: 1 行を 1 ブロックが共有メモリ上で受け持つ行ふるい。法が幅未満の合同式は共有メモリへ加算する（法 512 以下は warp で 1 合同式を分担）。法が十分大きい合同式（既定は 128·w 以上）は Franke–Kleinjung の簡約基底で当たり位置だけを列挙し（1 当たりあたり定数時間）、行ごとのバケットに `x<<11 | weight` を積む。幅4096〜12288の既定経路は共有メモリ上で候補判定まで行い、代数側の生存点で有理側の処理を絞る。小さいタイル等の従来経路は行をグローバルメモリへ書き戻す。中間の法は 64 行単位の行ウォーク。従来経路ではバケット溢れや FK 基底を持たない合同式をグローバルメモリへ直接加算し、新経路では溢れを検知するとタイルを従来経路で再計算する。special-q 自身の根（全点に当たる）はウォークせず定数バイアスとして扱う。
- **候補判定**: まず全点を軽いカーネルで判定する。単精度（タイルごとに 2 の冪でスケール）の誤差上界付き評価で棄却し、残りを倍精度で評価し、それでも棄却できない点だけを並べる。並んだ点のみ厳密な多倍長ノルムで判定する。浮動小数点による棄却はすべて誤差上界で保証され、結果は厳密判定と一致する。
- **resieve**: 生存候補を 1 bit/点のビットマップ（L2 に載る大きさ）で表し、1 回の走査で候補ごとの固定枠へ素因子を書き出す（溢れたら正確な件数から CSR を作って 2 回目の走査に切り替える）。法が幅未満の素数は試し割り、大きい法は FK 列挙、中間は行ウォーク。最終候補の分だけ compact して転送する。
- **補因子**: 128bitまでの残余をGPUで処理する。まず全候補の両側を素数判定とサイズ判定で分類し、分解が必要で、かつ他方の側が棄却されていない側だけを集める。64bit以内は協調Brent、ECMの順。65～128bitは両側の軽量ECM/Brentを先に試し、未解決分に設定済みのECM・Brentの本探索を行う。1件に1ブロックを割り当て、各スレッドが別の曲線・写像を探索する。Montgomery算術はCUDAの `__umul64hi` で64bit積の上位語を取り、128bit上端の桁上がりも保持する。GPUの証明書はCPUが素数性・積を厳密検証する。従来の64bit経路で未解決になったものはCPU参照へ送るが、65～128bit経路の本探索はGPUで完結する。`--ecm-b1`, `--ecm-b2` を指定可能（B2=0が既定）。`--audit` はCPUによるGPU棄却の再確認を行う。
- **パイプライン**: 複数のタイルをそれぞれ別の non-blocking CUDA stream で同時に処理する（`--gpu-inflight`、既定6枚。`GNFS_PROFILE` 指定時は常に1枚。RSA-129 規模のタイルは1枚あたり約 0.4 GB のデバイスメモリを使う）。1タイル内の同期・転送の待ちを他のタイルのカーネルで埋める。デバイスメモリは stream ごとの stream 順序プールで再利用する。CPU は最も古いタイルから順に Relation を多スレッドで厳密に検証・保存する（ノルムと素因子の積、素数性）ため、出力は同時処理数によらない。進捗・終了時の `backend_seconds` は各タイルの所要時間の合計で、同時処理分が重なるため実経過時間より大きくなる。
- **filtering / LA**: degree-1 singleton purge と degree-2 merge を反復し、履歴を XOR DAG に保持して依存関係を元の Relation ID に戻す。残った行列は疎 Gaussian elimination。大きな入力では Relation が 10% 増えるまで再実行しない。

## ディスクベースの Relation 収集

ふるい・取り込み・CADO後処理のログには、ホストのローカル日時・ミリ秒・UTCオフセットを付ける。例：`[2026-12-01 09:12:34.567+09:00] Info:Linear Algebra: Starting`。CADOの出力はホストで受信した時刻を使い、端末と `<work-dir>/finish.log` に同じ時刻付きの行を記録する。本文内のETA等は元の表記を保持する。`factor ...` や設定JSONの標準出力、関係式・多項式ファイルは従来の形式を使う。変更は次回起動から適用される。

進捗表示は既定で **10 タイルごと**。`--log-every 1` で毎タイル、`--log-every 0` で進捗行を停止できる。終了時には10個未満の端数も表示する。`batch_tiles`、`first_tile`、`tile` が集計対象を示し、points・候補・verified・区間時間はそのまとまりの合計、q/root と limbs は最後のタイルの値になる。エラー・最終結果・監査用のログは表示頻度によらず出力する。

1行を文字列化してから stderr に1回で書き出す。関係式の保存・rename は引き続きタイルごとに行い、表示頻度は manifest の設定照合には含めないため、既存ジョブでも変更できる。最終の `progress_log_seconds` は進捗行の書式化と書き込みに要した累積経過時間であり、端末の非同期描画時間を表す値ではない。GPU 処理と重なるため backend_seconds に単純加算しない。

GPU 実行の終了時には `gpu_memory` 行に、デバイスメモリプールで要求したバイト数のピーク（`requested_peak`）、cuMemAlloc で確保しているバイト数のピーク（`reserved_peak`、貸出中と再利用待ちの合計）、貸出中ブロックのピーク（`live_bucket_peak`）、cuMemAlloc の回数、再利用の回数、メモリ不足で解放した回数（`trims`）、ホスト↔デバイスの転送バイト数を表示する。カウンタはデバイスの同期を伴わない。

同じコマンドを繰り返し測るには `bazel run //:bench -- --out <dir> --runs 3 --label warm -- <gnfs_native のパス> N ... --relation-dir {rels}` を使う。実行ごとに `<dir>/run-<i>/rels` を新しく作って `{rels}` に入れる。環境（commit・OS・CPU・RAM・GPU・`GNFS_` 環境変数）、実行時間、子プロセスのピークRSS、ログの集計値、raw 件数・(a,b) の異なり数とその SHA-256・シャードのバイト数を `bench.json` と `bench.csv` に保存する。`--label` は NVRTC キャッシュの warm/cold など、自動では判別しない条件の記録に使う。

RSA-129 の同じ300タイルを3回ずつ、stderr をファイルに出して測定した篩・検証・保存区間の中央値は、変更前 11.277 s、毎タイル表示 11.345 s、10タイル表示 11.369 s、進捗なし 11.444 s。実行間のばらつきがあり、全体の明確な高速化は確認できなかった。10タイル表示では進捗行が300→30行となり、書式化・書き込み時間は0.01029→0.00115秒へ減少した。実際の端末描画環境による差は未測定。

`--sieve-only --relation-dir <dir>` は各タイルを `tile-<index>.rels` として出力して終了する。`--relation-dir` だけでは後処理も実行する。先頭行にタイルの q・根・格子基底・領域を記録する。`manifest.txt` で設定を照合し、完了ファイルのあるタイルをスキップする。書き込み完了後に同一ディレクトリ内で rename する。全 Relation の RAM 保持を避ける。同一ディレクトリへの複数プロセスの同時書き込みは非対応。別 q 範囲の仕事は別ディレクトリに分ける。電源断に対する fsync 保証はない。

出力形式は CADO `las` と同じ `a,b:rational_hex_factors:algebraic_hex_factors`。a,b は十進、素因子は十六進で、重複を含む完全なリスト。各 norm をホストで厳密に計算し、素因子の積と一致することを確認してから出力する。CADO-NFS への import は通常モードの `//:gnfs` が行い、小規模入力で filter/LA/sqrt まで、RSA-129 で import と singleton purge まで検証済み。

Pythonの形式確認・gzipバンドル作成は、128シャードずつ独立したプロセスに分配する。`--threads N` はPython取り込みの最大プロセス数とCADOのスレッド数を指定し、省略時は全論理CPU数を使う。仕事が少ない場合はバンドル数まで減らす。数学的な再検証は `--verify-relations` 指定時だけ新規シャードに行う（既に取り込んだデータは対象外）。既存データも完全再検証したい場合は別の `--work-dir` を使う。`--recheck-imported` は元シャードのSHA-256照合だけを行う別のオプション。ワーカーは個別の一時ファイルに書き、親だけがソース順でバンドルとinventoryを確定する。形式確認や再検証の失敗時には未確定の一時ファイルを片付け、確定済みバンドルを保持して再開できる。既存関係式・gzipバンドルの形式は維持し、取り込み履歴はSQLiteへ自動移行する。

取り込み履歴はPython標準のSQLite（`imports.sqlite3`）に差分保存する。128シャードごとに、そのバンドルの追加レコードだけを1トランザクションで確定し、既存履歴全体のJSON化・書き直しを省く。途中で失敗したトランザクションは取り消され、確定済みバンドルは再開時に再利用する。既存の `imports.json` は初回だけ読み込んで一括移行し、以降はSQLiteを正として使う。旧JSONはバックアップとして保持し、更新しない。移行そのものもトランザクション化しており、中断した場合は次回にやり直せる。追加ライブラリのインストールは不要。

`--verify-relations` の素数キャッシュはワーカーごとに最大100万個で、通常取り込みでは使わない。既定の進捗は `imported raw reports=... shards=...`、数学的な再検証時は `validated raw reports=... shards=...`。どちらも今回のバンドルの件数で、累計は `available raw reports` に表示する。実行中プロセスには変更が反映されず、次回の `bazel run` から新しい処理を使う。

GPUのふるい・補因子処理とC++の保存前CPU検証は既に並行する。既定ではGPUを6タイル進行させ、古いタイルの結果をCPUで検証・保存している間に、次のタイルをGPUで処理する。同じタイルのCPU検証はGPUの結果が揃ってから始まる。Pythonの取り込みは収集の子プロセスが終了してから呼び出す別段階のため、GPU収集とは重ならない。今回省いたのはその段階の重複した数学的再検証で、gzip化・取り込みは引き続き収集後に行う。

RSA-100の同じ10,000シャード／737,047 raw reportsを、Windows・Python 3.12・20論理CPUで直列→並列→並列→直列の順に比較した。再検証・gzip化・inventory保存の中央値は変更前19.750秒、20プロセス版4.987秒で、約3.96倍。4回ともSHA-256と件数を含むinventoryが一致した。これは取込処理だけの速度で、収集・CADOのfilter/LA/sqrtを含まない。測定は `out/parallel-verify/` に保存する。

同じ関係式が複数のspecial-q格子から出ることがある（special-q の範囲が因子基底の上限より下にあり、代数側ノルムが範囲内の素数を複数含むとき）。収集側では重複を除かず、検証を通った関係式をすべて保存する。保存内容はタイルごとに決まり、処理順・中断・再開・q範囲の分割に依存しない。厳密な重複除去は後段（CADO・Msieve の filter、ネイティブ end-to-end モード）が正規化した (a,b)（b>0）で行う。`GNFS_GEOMETRIC_DEDUP=1` は以前の幾何学的な重複推定（より小さい special-q の格子で出力済みとみなして捨てる）を有効にする診断用の設定で、lpb1・mfb1・ふるいの近似判定・有限予算の補因子分解を考慮しないため、異なる関係式を失うことがある。件数は終了時の `duplicates_skipped` と `dedup=` に表示する。`manifest.txt` の末尾 `raw-v2` は全件保存のディレクトリ、`raw-v1` はこの推定で書いたシャードを含む可能性があるディレクトリ（以前に作ったものを含む）を表す。`raw-v1` のディレクトリへの全件保存での追記は警告を出して続行し、`raw-v2` のディレクトリでの `GNFS_GEOMETRIC_DEDUP=1` はエラーにする。

ネイティブの end-to-end モードは `--checkpoint <file>` で再開できる。`--tiles 0` は無制限、q 範囲がある場合はその範囲が尽きるまで。

`GNFS_GPU_DEVICE` は CUDA の ordinal（既定 0）。`GNFS_NVRTC_CACHE` にユーザー自身が管理する信頼できるディレクトリを指定すると SM・ソース・固定コンパイル設定をキーに CUBIN をキャッシュする。`GNFS_NVRTC` を手動設定したときはキャッシュを無効化する。複数 GPU には別プロセス・別 q 範囲を割り当てる。

## 検証ツール

- `--audit`: GPU の候補・残余・候補座標・resieve の素因子を、独立に列挙した CPU 参照と照合する。性能計測では外す。
- `--exact-audit`: タイルの全点について、Boost によるノルムを B 以下の**全素数**と special-q で試し割りし、補因子を予算無制限で分解する独立参照を計算する。結果と照合して `missed_by_sieve` / `missed_by_cofactor` を報告し、参照集合外の Relation を報告した場合は異常終了する。全点 × 全素数のため小さいタイル向け。60 bit の例で recall は 99.95%。
- `GNFS_PROFILE=1`: カーネルごとの実時間を終了時に表示する（各起動後に同期するため計測専用）。
  あわせて各段階の件数（判定通過点、残余フィルタ通過、分解対象、resieve の当たり数）を表示する。
- `GNFS_FK_MIN`, `GNFS_COOP_MAX`, `GNFS_NO_GATHER=1`: 診断用。FK 列挙を使う最小の法、warp 分担する最大の法、共有メモリ行ふるいの無効化。結果は変わらず速度だけが変わる。
- `tools/cado_compare.py`: CADO `las` の出力と `--sieve-only` のシャードを special-q ごとに突き合わせる。CADO にしかない Relation について、シャードに記録したタイル基底での座標を計算し、領域外か本当の取りこぼしかを分類する。

CADO-NFS との比較手順（`tools/cado/Dockerfile`）:

```sh
docker build -t cado-nfs-local tools/cado
docker run --rm --hostname buildkitsandbox -v "$PWD/polys:/w" cado-nfs-local bash -c "cd /w && \
  /cado/build/buildkitsandbox/sieve/makefb -poly rsa129.poly -side 1 -lim 6000000 -maxbits 13 -out rsa129.roots1.gz -t 20 && \
  /cado/build/buildkitsandbox/sieve/las -poly rsa129.poly -fb1 rsa129.roots1.gz -lim0 6000000 -lim1 6000000 \
  -lpb0 28 -lpb1 28 -mfb0 56 -mfb1 56 -ncurves0 11 -ncurves1 13 -I 13 -q0 1000000 -q1 1003000 -t 20 -out las.txt"
bazel run //:gnfs -- <RSA-129> --poly-file $PWD/polys/rsa129.poly --B 6000000 --lp 268435456 \
  --width 8192 --height 4096 --q-min 1000000 --q-max 1003000 --tiles 0 --sieve-only --relation-dir $PWD/rels
python tools/cado_compare.py --poly polys/rsa129.poly --ours rels --cado polys/las.txt --B 6000000 --lp 268435456
```

## 主要引数

|引数|意味|
|---|---|
|`--B`, `--lp`, `--k`|因子基底上限、large prime 上限、片側の最大追加素因子数（両側共通）|
|`--width`, `--height`, `--tiles`|タイル形状と探索予算|
|`--log-every`|進捗の集計間隔（既定10、1=毎タイル、0=進捗なし）|
|`--gpu-inflight`|GPU で同時に処理するタイル数（既定6）|
|`--q`, `--q-min`, `--q-max`, `--q-tiles`|special-q/root ごとの探索|
|`--power`, `--slack`, `--all`|Hensel lift 上限、候補閾値余裕、閾値無視|
|`--rho`, `--curves`, `--ecm-b1`, `--ecm-b2`|残余因数分解予算|
|`--degree`, `--poly-file`, `--write-poly`, `--poly-keep`, `--poly-seconds`|多項式選択/入出力。poly-seconds は通常モードの大入力の CADO 探索予算|
|`--la-every`, `--dependencies`, `--chars`|ネイティブ LA 関連|
|`--sieve-only`, `--relation-dir`, `--checkpoint`|永続化と再開|
|`--audit`, `--exact-audit`, `--cpu`, `--plan`|照合、CPU、探索計画|
|`--verify-relations`|新しく取り込むシャードの数学的な証明書をPythonでも再検証（既定は省略）|
|`--recheck-imported`|取り込み済み元シャードのSHA-256を再確認|

`--small`, `--batch` は互換のため受理するが、現在のふるいでは使わない。

## 残存制約

- CADO の [params.c130](https://github.com/cado-nfs/cado-nfs/blob/master/parameters/factor/params.c130) の `rels_wanted=30000000` は収集目標であり、RSA-129 に数学的に必要な固定件数ではない。lim0=6M / lim1=7.5M、lpb0=28 / lpb1=29 に対する設定で、本実装の対称上限と条件も異なる。必要量は重複と singleton 除去後の excess で判断する。ネイティブ filtering / LA / sqrt はこの規模に不向きであり、`//:gnfs` は大規模後処理に CADO-NFS を利用する。raw rels/s から LA・平方根を含む完走時間は予測できない。
- N に固定桁数上限はない。ただし factor base / q / prime power はuint32、lpと素因子証明書はuint64、座標は int64、タイル点数は scan 添字範囲、GPU ノルムは 64 limb（2048 bit）までに制限される。
- Kleinjung/Murphy E 多項式選択は Docker 内の CADO-NFS を利用する。ネイティブでの同等実装、side別のlim、CADO の J 自動調整、最適化 ECM Stage 2、一般の number field sqrt、プロセス内 multi-GPU は未実装。
- 大入力を受理してノルムを計算できることと、十分な Relation が集まり因数分解に成功することは別。既知の因子を参照するコードはない。
- 添付の Lean 証明は `proofs/` に保持。floor-sum、Montgomery、非モニック平方根、履歴 DAG、現在の GPU ふるいに Lean 検証はない。CPU の differential test は形式証明ではない。

## 参考資料

- Eric Lu / Cognition, *Factoring RSA-260* (2026-09-09): https://cognition.com/blog/factoring-rsa-260
- Samuel J. Li, *Almost Factoring RSA-260* (2026-09-09): https://samuelj.li/blog/2026-09-09-almost-factoring-rsa260/
- CADO-NFS: https://cado-nfs.gitlabpages.inria.fr/
- CADO-NFS import documentation: https://github.com/cado-nfs/cado-nfs/blob/master/scripts/cadofactor/README.md
- Msieve NFS relation interchange: https://github.com/azet/msieve/blob/master/Readme.nfs

上記の設計と公開インターフェースを参照した独自実装であり、CADO-NFS、msieve や RSA-260 の GPU 実装のソースコードは転載していない。

## 検証

`TEST_RESULTS.txt`, `test_logs/` を参照。

## 初回収集とホスト検証の改善（2026-11-30）

初回は目安の件数までまとめて収集する。既定の lp では RSA100 が2,603,620件、RSA-129が18,597,283件（従来の目安の0.83倍）。これは raw reports の開始目安であり、必要総数の確定値ではない。既に目安以上あるジョブや `--filter-only` は追加収集せず後処理へ進む。`--max-tiles` があれば常にその上限を優先する。

ホスト検証はワーカーをタイル間で再利用し、検査済み素数をワーカーごとに上限65,536件まで保持する。通常の GPU 実行では CSR の証明書を直接参照し、全候補のリスト複製・整列を省く。raw export に不要なパリティ文字列も生成しない。両ノルム・残余・素因子の積・素数性の厳密検証は維持する。GPU は確定棄却した候補の素因子証明書をホストへ送らず、協調補因子処理で重複していた素数判定をまとめる。`--audit` は全候補の証明書と CPU 参照検証を維持する。

RTX 4090 / Windows / 20論理CPU、同じ RSA100 多項式、B=650000、lp=2^25、2048×1024、q≥180000の最初の1,000タイル。変更前後を交互に各3回実行した中央値（CUBINを暖機、`GNFS_PROFILE`無効）。

|区間|変更前|変更後|
|---|---:|---:|
|ホスト検証・保存 / タイル|3.138 ms|1.945 ms|
|GPUバックエンド / タイル|4.477 ms|4.360 ms|
|パイプライン全体 / タイル|4.672 ms|4.534 ms|

ホスト時間は38.0%減、全体の処理速度は約3.0%向上。GPU とホストが重なるため、各時間は加算しない。6実行とも79,072件の関係式とSHA-256が一致した。これはふるい区間の比較で、多項式選択や後処理の時間を含まない。

取り込み済み60,000シャード／3,448,209 raw reportsの再開準備は、元シャードの再確認ありで7.156秒、既定の省略時は0.461秒（各2回の中央値）。新規シャードの形式確認は省略しない。数学的な再検証は現在 `--verify-relations` 指定時だけ行う。測定ログは `out/host-speed/`、検証範囲は `TEST_RESULTS.txt` に記録する。

## Cognition の GPU ふるい設計の取り込み（2026-11-30）

[Cognition の公開実装](https://github.com/cognition-research/cado-nfs-public/blob/b5ca9c4fd3e331edc8978f93830f8de1e8dda70c/gpu-siever/src/sieve_core_gpu.cu) を参考に、代数側を先に判定し、その生存点だけ有理側の疎な当たりを書き出す方式を独自実装した。各行のスコア加算から候補判定まで共有メモリ上で完結させ、全点のスコアをグローバルメモリへ書き戻す処理を省く。32-bit のスコア精度を維持し、8192×4096 のタイルでは従来のスコア配列2枚・計256 MiBを確保しない。別途バケット等を使うため、これは総VRAM使用量の削減値ではない。

係数と座標を2の冪で正規化し、丸めとアンダーフローを含む誤差範囲全体が同じ2進指数に入る場合だけ閾値を確定する。それ以外は多倍長整数で判定する。出力前のノルム・残余・素因子の積・素数性の検証も維持する。バケットや候補リストの容量不足は検知し、そのタイルを従来方式で計算し直す。

既定では幅4096〜12288のタイルに適用する。RSA100の既定の幅2048では新方式の効果が安定しなかったため、従来方式を自動選択する。`--all` と共有メモリに収まらない幅も従来方式を使う。診断用の `GNFS_FUSED_SIEVE=0` で無効化、`=1` で共有メモリに収まる小さい幅でも強制できる。通常は既存のコマンドのままでよい。

既存の CUDA Driver API / NVRTC を使い、Linux固有APIや追加ライブラリ依存は導入していない。Windows と Linux 共通のコードであり、両OSのCIに GPU 不要の `//:nvrtc_smoke` を追加した。ローカルでの実機測定は Windows / RTX 4090 のみ。

RTX 4090 / Windows / 20論理CPU / 同時6タイル、CUBIN暖機済み・プロファイル無効で、変更前後を交互に各3回測定した。下記はふるい・ホスト検証・保存を含む実経過時間の中央値。

|入力と測定範囲|変更前|変更後|出力関係式数|
|---|---:|---:|---:|
|RSA100、2048×1024、最初の1,000タイル|2.47330 s|2.45724 s|79,072|
|RSA-129、8192×4096、最初の220タイル|1.98122 s|1.82649 s|80,368|

RSA-129の所要時間は7.8%減、処理速度は約8.5%向上。RSA100はほぼ同等で、明確な高速化は確認できない。どちらも全6実行で関係式の内容・順序とSHA-256が一致した。RSA100はB=650000、lp=2^25、q≥180000、RSA-129はB=6000000、lp=2^28、q≥25000で同じ多項式を使った。多項式選択・因子基底準備・後処理を含む完走時間の比較ではない。測定ログは `out/cognition-integration/`、詳細は `TEST_RESULTS.txt` を参照。

## 取り込み履歴の差分保存（2026-11-30）

約35MB・228,352シャードの既存履歴に128シャードずつ32回、計4,096シャード分のメタデータを追加する比較。Windows / Python 3.13、JSON→SQLite→SQLite→JSONの順に各2回測定した。履歴更新部分の中央値は全体JSON保存7.2326秒、SQLite差分保存0.1030秒で約70倍。最終的な全レコードとバンドル順序が一致し、旧JSONも変更していない。初回移行は約2秒で、以降の起動では不要。これは履歴保存だけの比較で、ふるい・gzip化・CADO後処理は含まない。ログは `out/inventory-speed/run-bp_xzhy2/`、テスト範囲は `TEST_RESULTS.txt` を参照。

実行中のPython処理には変更は反映されない。現在の処理を止めて同じコマンドで再起動すると、確定済みの取り込み履歴を引き継いで新方式を使う。
