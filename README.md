# GNFS CUDA / NVRTC v0.2.9

実験的な GPU GNFS。v0.2.8 を拡張し、CADO-NFS の classic polynomial 形式、非モニック・偶数次数、Relation シャード、疎合同式列挙、Montgomery 64-bit、degree-2 merge を実装した。RSA-129 以上の入力は受理できるが、RSA-129 の完走は未実証。CADO-NFS と同等の完成度・性能を主張するものではない。

## ビルド

Windows x64 / Linux x64 / Linux ARM64 を想定。Bazelisk（Bazel 8.5.0）と NVIDIA ドライバを用意する。LLVM/MinGW-w64、Linux sysroot、Boost、Python、NVRTC 13.0.2 は Bzlmod / repository_rule で取得する。MSVC、nvcc、システムの CUDA Toolkit は不要。v0.2.8 と同じ依存関係を使う。

```sh
bazel test //:unit //:wide_unit //:advanced_unit //:cpu_e2e //:scale_cpu //:advanced_cpu --test_output=all
bazel build //:gnfs
bazel test //:nvrtc_smoke --test_output=all
bazel test //:gpu_e2e //:scale_gpu //:advanced_gpu --test_output=all
```

CPU のみで実行する場合は `bazel run //:gnfs_cpu -- 100160063 --cpu`。GPU は `bazel run //:gnfs -- 100160063`。`--audit` は GPU と CPU の独立した行列挙・残余・候補座標・resieve CSR を照合する。性能計測では外す。`--config=ada` 等は後方互換の別名で、実際の SM は実行時検出する。

実機で最初に `advanced_gpu` を実行すること。新規 CUDA カーネルの NVRTC コンパイル・実行はこの配布物の作成環境では未検証。

## 多項式と入力

N は十進任意精度整数。`--degree` は 3 以上の偶数/奇数。既定の次数、B、lp は初期ヒューリスティックであり、CADO のチューニング済みパラメータではない。大入力で B/q を省略すると special-q の範囲を `[max(2,B/2),lp]` とする。`--auto-q` は B を指定した場合にも有効。`--q 0` は従来の通常格子。

内部選択では大入力に対し balanced base-m 候補を生成し、係数のサイズと小素数の affine root count からなる近似スコアで順位付けする。`--poly-keep` は評価する既約性証人付き候補数、`--poly-attempts` と `--poly-primes` は探索予算。これは Kleinjung polyselect や正確な Murphy E ではない。

CADO-NFS の classic `n:`, `Y0:`, `Y1:`, `c0:` ... `cd:`, `skew:` ファイルを読み込める。`--poly-file` で指定し、共通根の合同式と primitive polynomial を検証する。`poly0`/`poly1` 形式は未対応。スキューは最も近い 2 の冪へ丸め、special-q 格子の Gauss reduction に利用する。`--write-poly` で内部選択多項式を同形式で保存する。ファイル指定には絶対パスを推奨（Bazel run の作業ディレクトリ対策）。

```sh
bazel run //:gnfs -- 100160063 --plan --write-poly /absolute/path/job.poly
bazel run //:gnfs -- 100160063 --poly-file /absolute/path/job.poly --audit
```

非モニック f の leading coefficient を C として、平方根処理は β=Cα、H(T)=C^(d-1) f(T/C) のモニックモデルを使う。合理側 g=Y1 a+Y0 b に対し、依存集合の個数を偶数にする列を追加し、平方根に (C/Y1)^(count/2) mod N の補正を適用する。偶数次数を含む有限体 Tonelli–Shanks と p-adic lifting の後で、厳密な平方および平方合同・GCD を検証する。

ネイティブの平方根は inert prime witness が得られる多項式に限定される。leading coefficient と交わる代数側 norm または b、分岐素数に関する関係式は保守的に除外する。一般の素イデアル分解を実装したわけではない。raw export はこの内部制限を適用せず、両ノルムの完全な因数分解を証明書として出力する。

## ディスクベースの GPU relation collection

`--sieve-only --relation-dir <dir>` は、各タイルを `tile-<index>.rels` として出力する。`manifest.txt` で設定を照合し、完了ファイルのあるタイルをスキップする。書き込み完了後に同一ディレクトリ内で rename する。ネイティブ LA を実行せず、全 Relation の RAM 保持を避ける（1 タイルのみ）。同一ディレクトリへの複数プロセスの同時書き込みは非対応。別 q 範囲の仕事は別ディレクトリに分ける。電源断に対する fsync 保証はない。

出力形式は GGNFS/CADO 系の `a,b:rational_hex_factors:algebraic_hex_factors`。a,b は十進、素因子は十六進で、重複を含む完全なリスト。各 norm をホストで厳密に計算し、素因子の積と一致することを確認してから出力する。CADO-NFS のスクリプトには `tasks.sieve.import` があるが、外部作成 relation ファイルは公式にサポート対象外で、追加のメタデータを要求する場合がある。本版は CADO の `las` の drop-in replacement ではない。CADO の実機 import、renumber、purge、merge、BWC、sqrt は未検証。CADO ソースは同梱していない。

ネイティブの end-to-end モードは旧版と同様に `--checkpoint <file>` で再開できる。ただし内部フォーマットを v0.2.9 に更新しており旧版の journal を混用しない。`--tiles 0` は無制限、q 範囲がある場合はその範囲が尽きるまで。

`GNFS_GPU_DEVICE` は CUDA の ordinal（既定 0）。`GNFS_NVRTC_CACHE` にユーザー自身が管理する信頼できるディレクトリを指定すると SM・ソース・固定コンパイル設定をキーに CUBIN をキャッシュする。`nvrtc_smoke` はキャッシュを使わない。`GNFS_NVRTC` を手動設定したときはキャッシュを無効化する。複数 GPU には別プロセス・別 q 範囲を割り当てる。プロセス内の非同期 multi-GPU は未実装。

## 改良内容

- 疎な合同式では floor-sum の Euclidean recurrence を使い、ヒット数の prefix から空行を飛ばす。密な合同式と係数非可逆の場合は従来の行並列列挙を維持。Franke–Kleinjung の実装そのものではない。切り替え基準はヒューリスティックであり GPU 性能未測定。
- GPU resieve は CSR のうち最終候補の prime hit list のみを compact して転送する。ホストは厳密なノルムと素因子の積を照合し、audit で独立した再列挙も行う。候補ゼロ時は CPU の再走査を行わない。GPU definitive reject と unresolved を区別する。
- 64-bit 残余の Miller–Rabin / Pollard rho / ECM に Montgomery 算術を使用。CUDA は `__umul64hi`、CPU は portable 32-bit 分解。`--ecm-b1` と `--ecm-b2` を指定可能。B2=0 が既定で Stage 2 無効。Stage 2 は各素数による直接 continuation で、GMP-ECM 型の BSGS 最適化はない。
- degree-1 singleton purge と degree-2 merge を反復。履歴を XOR DAG に保持し、依存関係を元の Relation ID に厳密に戻す。残った行列は疎 Gaussian elimination。GPU Block Wiedemann は未実装。
- 同一 q/root の合同式変換を再利用。GPU の密/疎 entry group は tile 内で sieve と resieve に再利用する。カーネルの CUfunction handle キャッシュを追加。

## 主要引数

|引数|意味|
|---|---|
|`--B`, `--lp`, `--k`|因子基底上限、large prime 上限、片側の最大追加素因子数（両側共通）|
|`--width`, `--height`, `--tiles`|タイル形状と探索予算|
|`--q`, `--q-min`, `--q-max`, `--q-tiles`|special-q/root ごとの探索|
|`--power`, `--slack`, `--all`|Hensel lift 上限、候補閾値余裕、閾値無視|
|`--small`, `--batch`|直接加点境界、GPU row-task バッチ|
|`--rho`, `--curves`, `--ecm-b1`, `--ecm-b2`|残余因数分解予算|
|`--degree`, `--poly-file`, `--write-poly`, `--poly-keep`|多項式選択/入出力|
|`--la-every`, `--dependencies`, `--chars`|ネイティブ LA 関連|
|`--sieve-only`, `--relation-dir`, `--checkpoint`|永続化と再開|
|`--audit`, `--cpu`, `--plan`|照合、CPU、探索計画|

## 残存制約・完成基準

- N に固定桁数上限はない。ただし factor base / lp / q / prime power は uint32、座標は int64、tile は scan 添字範囲に制限される。入力の大きさに応じて GPU norm limb 数を決める。64-bit を超える cofactor は CPU fallback。warp 協調多倍長 Montgomery は未実装。
- 本格的な Kleinjung/Murphy E、side 別の lim/lpb/mfb、適応的なパラメータ最適化、bucket / Franke–Kleinjung 高性能 siever、最適化 ECM Stage 2、外部記憶 filtering、GPU Block Wiedemann、一般の number field sqrt、非同期 CUDA stream / multi-GPU は未完成。
- 実用規模の完走は未実証。大入力を受理してノルムを計算できることと、十分な Relation が集まり因数分解に成功することは別。RSA-129 を含め、既知の因子を参照するコードはない。
- 添付の Lean 証明は `proofs/` に保持。今回追加した floor-sum、Montgomery、非モニック平方根、履歴 DAG に新しい Lean 検証は行っていない。CPU の differential test は形式証明ではない。

## 参考資料

- Eric Lu / Cognition, *Factoring RSA-260* (2026-09-09): https://cognition.com/blog/factoring-rsa-260
- Samuel J. Li, *Almost Factoring RSA-260* (2026-09-09): https://samuelj.li/blog/2026-09-09-almost-factoring-rsa260/
- CADO-NFS: https://cado-nfs.gitlabpages.inria.fr/
- CADO-NFS import documentation: https://github.com/cado-nfs/cado-nfs/blob/master/scripts/cadofactor/README.md
- Msieve NFS relation interchange: https://github.com/azet/msieve/blob/master/Readme.nfs

上記の設計と公開インターフェースを参照した独自実装であり、CADO-NFS、msieve や RSA-260 の GPU 実装のソースコードは転載していない。

## 検証

`TEST_RESULTS.txt`, `test_logs/` を参照。`README_V028.md` は旧版情報。Bazel、NVRTC、GPU 実機、Windows 上でのコンパイル、CADO import、性能比較は本版の生成環境では未検証。
