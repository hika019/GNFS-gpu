# GNFS GPU

実験的な GPU GNFS です。`//:gnfs` は関係式の収集から因数の検証まで実行します。小さい入力はネイティブ処理、大きい入力と `--relation-dir` を指定したジョブは Msieve の filter・線形代数・平方根を使います。多項式を指定すれば Docker・WSL は不要です。Msieve はビルド時に取得し、ソースをこのリポジトリには含めません。

## ビルドと実行

Bazel と NVIDIA ドライバを用意します。LLVM、Boost、Python、NVRTC、Msieve の依存関係はビルド時に取得します。MSVC、nvcc、CUDA Toolkit の手動インストールは不要です。

```sh
bazel build //:gnfs
bazel run //:gnfs -- 100160063
bazel run //:gnfs -- 100160063 --cpu
```

保存先を指定する場合の例です。

```sh
bazel run //:gnfs -- 1000000016000000063 --relation-dir out/example/relations --B 3000 --lp 60000 --width 256 --height 128 --q-min 1000 --q-max 1400 --tiles 3 --threads 2
```

200 bit を超える入力には良い多項式が必要です。`--poly-file polys/rsa129.poly` のように指定します。省略時の多項式選択には Docker 上の CADO-NFS を使います。Docker が利用できない場合は、収集を始めず `--poly-file` の指定を案内します。大入力の多項式選択はネイティブ化していません。

## 保存と再開

同じコマンドで再開できます。N・多項式・収集設定は保存した manifest と照合します。作業先は既定で `<relation-dir>.work`、必要な場合は `--work-dir` で変更できます。大入力では収集先と作業先の下に `native-large` を使います。

- `--cpu`: 初回と不足分の収集を CPU で行います。
- `--threads`: 取り込みの並列数と Msieve のスレッド数です。
- `--tiles`: 後処理を試す間隔です。不足なら同じ数のタイルを追加します。
- `--max-tiles`: 保存済み分を含む総タイル上限です。0 は無制限です。
- `--sieve-only`: 関係式の保存で止めます。この場合の `--tiles` は総タイル上限です。
- `--prepare-only`: 取り込みと Msieve 入力の準備だけを行います。
- `--filter-only`: 保存済みデータで後処理を試します。不足なら終了コード 1 です。
- `--verify-relations`: 新規取り込みの証明書を Python でも数学的に再検証します。
- `--recheck-imported`: 取り込み済みの元シャードのハッシュを再確認します。

保存前に CPU が両ノルムの素因子積・素数性・座標を厳密に検証します。取り込みではシャードの形式と末尾件数を確認し、不変の gzip バンドルと `imports.sqlite3` に保存します。Msieve 用の `msieve.sqlite3` は `(a,b)` の全ビットで重複を除き、確定済みバンドルは再読しません。filter をやり直すときだけ DB から数値順の入力を原子的に再生成します。メモリ使用量は関係式の総数に依存しません。

Msieve には `|a| < 2^63`、`0 < b < 2^64`、素因子 `< 2^48`、改行を含む行長 8191 バイト以下の関係式を渡します。範囲外はエラーにします。filter・線形代数・平方根のログは作業先の `msieve/` に保存します。入力と実行ファイルが同じで有効なチェックポイントがあれば線形代数を再開します。

全因数が非自明で積が N と一致した場合だけ `factor ...` と `factors.json` を出します。`filtering.json` に raw・distinct・duplicate 件数、工程時間、取得できたピークメモリ、行列サイズ・非ゼロ数・excess を記録します。同じ作業先を同時に使うことはできません。`.finish.guard` は削除しないでください。

## CADO を使う場合

CADO は任意の参照経路です。既存の `--cado-backend cpu`、`--cado-backend cognition`、`--image` など CADO 専用オプションを明示した場合だけ選びます。`--cpu` だけでは Msieve のままです。

```sh
docker build -t cado-nfs-local tools/cado
bazel run //:gnfs -- N --poly-file job.poly --relation-dir rels --cado-backend cpu
```

GPU 線形代数には `tools/cado-gpu` のイメージを構築し、`--cado-backend cognition` を指定します。CADO 経路には Docker と対応する実行環境が必要です。`--cado-gpus`、`--cado-lingen`、`--cado-mpi`、`--cado-hosts` はこの経路の設定です。`//:finish` は `//:gnfs` の互換名です。

## 計測と診断

収集側では関係式の重複を除かず、検証を通ったものをすべて保存します。厳密な重複除去は後段が正規化した `(a,b)` で行います。`GNFS_GEOMETRIC_DEDUP=1` は以前の幾何学的な除去を有効にしますが、正しい関係式を落とすことがあるため診断専用です。このとき保存先の manifest は `raw-v1` になります。

`--gpu-dispatch-profile auto|bounded|throughput` は実行制約の選択です。既定の`auto`は
CUDAのkernel execution timeout属性を照会し、watchdog有効時に`bounded`を選びます。
`bounded`は内部chunkを最大2^25点に分割し、補因子の軽量判定後に残る探索をCPUへ引き継ぎます。
search予算を削ってGPU棄却にはしません。全launchをevent計測し、観測1秒超またはdriver障害で
後続dispatchを停止します。event待ちは最大64件でstreamを同期し、追加同期回数も記録します。
これはTDRの防止保証ではありません。実行中kernelのpreemptや取り消しは行わず、
停止後はプロセスを再起動して確定済みshardから再開します。`throughput`は従来のGPU探索経路です。

`--gpu-memory-budget-mib N` はresident FB・全stream・未完了バッファを含む実確保量の上限です。
未指定時は初期空きVRAMの80%、指定時もその値との小さい方を使います。context・driver・他プロセスの使用量は
初期空き量に反映しますが、この上限はプロセスのpool確保量です。ボード全体の使用量の上限ではありません。
指定時はGPUタイルを直列化し、不足時はlogical tileの座標・出力順を保って内部chunkを分割します。
resident FBと1点の最小chunkも入らなければ明示エラーです。`--gpu-inflight` は未指定予算時の並行数です。

1 MiB超のバッファは1 MiB刻み、以下は従来の2冪classで確保します。返却時のCUDA eventが完了するまで
別streamへ再利用せず、完了済みcacheを通常のstream完了境界で最大256 MiB（予算以下）まで退避します。
未完了cacheは安全のため残し、実確保予算に算入します。通常evictionとOOM再試行では全context同期を要求しません。
`gpu_pool` と `gpu_pool_group` に全体・stream/用途別のcurrent/peak、padding、cache、hit、evictionを記録します。
resident FBは`purpose=resident`です。再利用された予約領域は現在の借り手へ帰属し直すため、用途別peakの和は全体peakではありません。

GPU 実行の終了時には `gpu_memory` 行に、デバイスメモリの要求量・確保量のピーク、確保回数、H2D/D2H の転送バイト数を出します。同じコマンドを繰り返し測るには `bazel run //:bench -- --out <dir> --runs 3 --label warm -- <gnfs_native のパス> N ... --relation-dir {rels}` を使います。

`entry_sharing` 行には共有hit/build/bypass、実際の構築回数と生成root数、共有indexとresident mutexの待ち時間・resident保持時間を出し、`//:bench` でも保存します。host threadの合計時間なのでwallへ加算できません。指標の意味と比較結果は [validation/issue7/README.md](validation/issue7/README.md) にあります。

`GNFS_SIEVE_BITMAP_AUDIT=1` は、成功した fused sieve の全 mark bitmap を非融合のスコア・exact mark と照合する診断です。全点スコアを追加確保するため、このモードの時間・メモリを通常実行の性能値には使いません。実サイズ16K領域の検証例は [validation/issue1/README.md](validation/issue1/README.md) にあります。

`GNFS_GPU_DEVICE` は使う GPU の番号（既定 0）、`GNFS_NVRTC_CACHE` はコンパイル済み GPU コードのキャッシュ先です。`GNFS_PROFILE=1` はカーネルごとの時間を表示しますが、毎回同期するため性能計測には使いません。`--audit` と `--exact-audit` は GPU の結果を独立した CPU 参照と照合します。

`throughput`プロファイルの`GNFS_KERNEL_TIMING=1` は追加の同期をせずにCUDA eventでGPU収集を計測します。`GNFS_KERNEL_SAMPLE_EVERY=16` で間引き、未指定の1で全件を測ります。cold/warmとoff/onの比較には `//:timing_study` を使います。再実行手順、実測overhead、工程別の内訳と制約は [docs/MEASUREMENT.md](docs/MEASUREMENT.md) にあります。

## 検証

```sh
bazel test //:unit //:wide_unit //:cpu_e2e //:advanced_unit //:advanced_cpu //:finish_unit //:polyselect_unit //:progress_e2e //:nvrtc_smoke //:bench_unit //:msieve_smoke //:msieve_e2e --test_output=errors
bazel test //:scale_cpu
```

実測値と未検証の範囲は [TEST_RESULTS.txt](TEST_RESULTS.txt)、Msieve の制約と評価は [docs/MSIEVE-EVAL.md](docs/MSIEVE-EVAL.md) に記録します。

`GNFS_DISPATCH_MAX_POINTS`でboundedの内部chunk上限を1〜33554432点へ下げられます。
既定は33554432点で、時間計測・観測上限は維持します。小さくしすぎるとlaunchと同期のoverheadが増えます。
