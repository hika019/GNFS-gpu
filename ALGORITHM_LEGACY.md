# CUDA GNFS — end-to-end research prototype

CUDA Toolkit 13.0+ / Linux (x86-64 または aarch64) / Windows x86-64 / C++17 / Bazel。
添付の Lean 4.19.0 の参照仕様を実際の整数因数分解パイプラインに接続する試作。
外部の因数分解エンジン (CADO-NFS, msieve, GMP-ECM 等) を呼び出さない。
**CUDA版は未コンパイル・未実行。CPU参照版のみ動作検証済み。実用RSA規模のGNFSではない。**

## ビルド（Bzlmod / CUDA Toolkit 自動取得）

Linux x86_64 または aarch64 (SBSA、DGX Spark)、Windows x86_64 を対象とする（Windows実機未検証）。Bazelisk（または `.bazelversion` の Bazel）、CUDA 13.0.2 対応のホスト C++ コンパイラ・リンカ・標準ライブラリ、ネット接続を用意する。GPU 実行時には対応 NVIDIA ドライバが必要。システムへの CUDA Toolkit、Boost、Python の事前導入は通常の Bazel ビルド・テストには不要。

```sh
# Ubuntu 24.04 等。Bazelisk は別途導入済みとする。
sudo apt install build-essential
bazel build //:gnfs
# GPU 別（いずれもホスト上でのネイティブビルド）
bazel build //:gnfs --config=ada         # RTX 4090 / sm_89
bazel build //:gnfs --config=blackwell   # RTX PRO 6000 / sm_120
bazel build //:gnfs --config=dgx-spark   # DGX Spark / sm_121
```

デフォルトは上記3アーキテクチャを含む。`//:cuda` は `//:gnfs` の互換 alias。
初回は NVIDIA の redist manifest に基づいて Bazel が CUDA 13.0.2 の必要コンポーネントを取得し、外部リポジトリ・キャッシュに展開する。`CUDA_HOME` や `/usr/local/cuda` は不要。`rules_cuda` の `cuda_library` で CUDA カーネルをコンパイルし、`cc_binary` でホストコードとリンクする。CUDA Runtime は静的リンクを指定している。CUDA ドライバは含まれない。

| 依存関係 | 管理 |
|---|---|
| CUDA 13.0.2、NVCC、CUB/CCCL、CUDA Runtime | Bzlmod / rules_cuda 0.4.0 + 同梱パッチ |
| Boost.Multiprecision | BCR 1.90.0.bcr.1 |
| テスト用 Python 3.12 | rules_python 1.9.3 |
| ホスト C++ コンパイラ、リンカ、sysroot | OS 側（完全 hermetic ではない） |
| NVIDIA Driver | OS 側 |

`rules_cuda` は正式版 0.4.0 を選択した。`single_version_override` により `patches/rules_cuda_windows_static.patch` を取得時に自動適用する。静的 Runtime は Windows で cudart_static.lib と cudadevrt.lib、Linux で従来の .a を選択する。依存関係の実解決・CUDA コンパイルは未検証であり、CCCL の include パス等の upstream 不具合が残る可能性がある。Bazel の lockfile は初回成功時に生成されるため、その後 Git にコミットすることを推奨する。

```sh
bazel build //:gnfs_cpu
bazel test //:unit //:cpu_e2e --test_output=errors
# GPU のあるホストで明示的に実行
bazel test //:gpu_e2e --config=ada --test_output=all
```

### Windows 11 (x86_64)

Visual Studio 2022 Build Tools の「C++ によるデスクトップ開発」と Windows SDK、MSVC v143 14.44 (VS 2022 17.14)、Bazelisk、および NVIDIA ドライバが必要。CUDA Toolkit は Bazel が取得する。MSVC/Windows SDK は自動導入しない。rules_cuda の Windows CI が選んでいる 14.44 を使用する。VS Installer で個別コンポーネント `Microsoft.VisualStudio.Component.VC.14.44.17.14.x86.x64` を選択できる。

Windows / Linux 共通のコマンド（補助スクリプト不要）:

```sh
bazel test //:unit //:cpu_e2e --test_output=all
bazel build //:gnfs --config=ada
bazel test //:gpu_e2e --config=ada --test_output=all
```

Bazel 標準の C++ toolchain がホスト OS とインストール済みコンパイラを自動検出する。`BUILD.bazel` の platform constraint により MSVC と GCC/Clang のフラグを分岐する。CUDA の Windows/Linux ライブラリ分岐は同梱パッチで行う。MSVC 14.44 が唯一のインストール済みツールセットであれば通常は追加設定不要。複数のツールセットがある場合、Bazel が CUDA 対応版を選ぶ保証はない。必要ならプロジェクトルートの `.bazelrc.user`（Git 対象外）で以下を指定する。パスとバージョンは実際の環境に合わせること。

```text
build:windows --repo_env=BAZEL_VC="C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC"
build:windows --repo_env=BAZEL_VC_FULL_VERSION=14.44.35207
```

MSVC 未導入の場合は Visual Studio Installer による導入が必要。Bazel 自体は MSVC/Windows SDK を自動インストールしない。

0.2.3 では補助ビルドスクリプトを削除し、Bazel のみを通常のビルド経路とした。Linux のネイティブ CPU 回帰試験の結果は TEST_RESULTS.txt を参照。Bazel 実行・Windows・GPU は未検証。

## 実行・検証

```sh
bazel run //:cuda -- 100160063 --B 100 --lp 300 --width 256 --height 32 --tiles 12
# 期待する因数: 10007, 10009（順序不定）
# CPU参照実装
bazel run //:cpu -- 100160063 --cpu --B 100 --lp 300 --width 256 --height 32 --tiles 12
# 各GPUスコアをCPUと突き合わせる + compact / trial / cofactor の照合
bazel run //:cuda -- 100160063 --B 100 --lp 300 --width 256 --height 32 --tiles 12 --audit
# special-q（q=11の全根を使用）
bazel run //:cuda -- 8051 --q 11 --B 40 --lp 100 --width 128 --height 16
# 自動試験
bazel test //:cpu_e2e --test_output=all
bazel test //:gpu_e2e --test_output=all
# GPUメモリエラー検査（Toolkit付属）
compute-sanitizer --tool memcheck ./bazel-bin/gnfs 8051 --B 40 --lp 100 --width 128 --height 16 --audit
```

stdoutは成功時 `factor <p> <q>` の一行。因数は非自明因数であり、一般には素数である保証はない。stderrは探索統計。終了0=因数発見、1=探索予算切れ、2=構成/実行エラー。偶数は2を直接返す。奇数の試験ケースでは入力Nに対して直接rho/ECMで因数分解するfallbackはない（rho/ECMは関係式のcofactorにのみ適用）。

| オプション | 既定値 | 意味 |
|---|---:|---|
| `--B` | 100 | 因子基底素数上限 |
| `--power` | 4096 | p^k のlift上限（p自体はBまで含む） |
| `--lp` | 1000 | 各残余素因子上限 |
| `--k` | 2 | 各側の残余素因子個数上限（多重度込み） |
| `--width`, `--height` | 256,32 | 各タイルの格子領域 |
| `--tiles` | 12 | j方向のタイル数上限 |
| `--q` | 0 | 0=恒等格子、それ以外=指定したspecial-qの全アフィン根（q<=B） |
| `--small` | 32 | 直接gatherする素数冪modulus上限 |
| `--batch` | 128 | イベント生成1バッチの因子基底エントリ数 |
| `--slack` | 0 | logスコアの追加マージン（64単位で自然対数1） |
| `--all` | off | log閾値を無視して原始候補を全検査 |
| `--rho` | 1000 | rho 1試行の反復上限（最大4 seed/分割） |
| `--curves` | 4 | ECM分割当たりの曲線数 |
| `--ecm-b1` | 100 | ECM stage 1上限 |
| `--chars` | 16 | 二次指標列数 |
| `--poly` | 自動 | `c0,c1,c2,m`（f=x³+c2*x²+c1*x+c0, f(m)=N） |
| `--audit` | off | CPU合同式参照、GPUスコア/候補/因子の照合。性能測定では外す |
| `--cpu` | off | GPUの代わりにCPU参照処理。GPUエラー時に暗黙fallbackしない |

## 実装と証明の対応

```
CPU: monic cubic polynomial selection / prime roots / Hensel / q basis
  ↓ tile, factor base
GPU: direct small prime score
  + row count → CUB scan → emit (position,weight)
  → CUB radix sort → CUB ReduceByKey → add score
  ↓ two-sided threshold + primitive check
GPU: stable compact → exact checked int64 norms
  → resieve count/scan/emit (candidate,p) → sort → CSR ranges
  → trial division → classify → rho queue → ECM stage1 queue
  → compact complete / norm-overflow records
  ↓ factor certificates
CPU: exact cpp_int norm/product + independent exact trial primality
  → ideal keys (p,r), sign, quadratic characters
  → relation dedup → iterative singleton filtering → GF(2) elimination
  → rational integer sqrt + algebraic p-adic sqrt → gcd → factors
```

- `src/core.hpp`: CUDA/CPUで共有する整数算術、ノルム、行剰余、分割検証、rho、Montgomery x/z ECM stage 1。
- `src/cpu.cpp`: 因子基底生成、素数冪lift、CPU参照ふるい・後処理。
- `src/gpu.cu`: CUB scan/sort/reduce、各段階のGPU処理。タイル単位にスコアを作るので別タイルのイベントは混合しない。中大素数は全行走査でありFranke–Kleinjung walkerではない。
- `src/main.cpp`: 多項式選択、special-q Gauss縮約、独立証明書検証、素イデアル復元、filtering、線形代数、平方根、CLI。
- `proofs/`: 添付されたLeanソース、原文説明、当時の検証ログをそのまま収録。今回Leanを再実行したわけではない。

| 参照定理 | 実装箇所 | 残る検証義務 |
|---|---|---|
| `lattice_hit_iff`, `rowHits_exact`, `rowHits_nodup` | `entries`, `row`, `count_rows`, `emit` | gcd一般化・固定幅・CUDA出力位置 |
| `score_perm`, `bucket_exact`, `reduction_exact` | `events`, `scatter_scores`, `direct` | CUB結果と機械メモリモデル |
| `gpu_threshold_exact`, `sieve_to_compact_exact` | `flags`, `pack` | log近似・GPU/CPU丸め・scan |
| `pack_indices`, `pack_no_collisions` | scan + pack, output_pack | scanとメモリアクセス |
| `strip_product`, `trial_product` | `strip`, `trial` | 固定幅算術、resieve完全性 |
| `reject_too_large` | `classify` | 残余上限の実装 |
| `checkedSplit_sound`, `split_preserves_product` | `split_stage` | rho/ECM自体の正当性・成功率 |
| `verifySide_exact`, `verifyRelation_sound` | `verify`, `recover_big` | 独立実装との精密化証明 |

### 数学上の境界

fはmonic irreducible cubicに限定。F(a,b)=a³+c2*a²*b+c1*a*b²+c0*b³、G(a,b)=a-m*b。
fの係数をbase-m展開から得て、有限体上根なしの素数を見つけることで三次多項式の既約性を確認する。選択失敗時は明示的にエラーを返す。非monic・一般次数・本格的な多項式選択は未実装。

原始性とmonic条件のため、代数ノルムを割る素数pではbがpを法として可逆。r=a/b (mod p) を復元し、f(r)=0とf'(r)≠0を検証する。分岐根・例外素イデアルの完全処理の代わりに、微分が零の関係式を棄却する。重複は(a,b)で除去。special-qは因子基底に含むため、事前除算せず他の素数と同じ方法で台帳に記録する。

素数冪では d=gcd(A,p^k)、d|Bj の条件を使い、modulusをp^k/dに縮めて等差数列を列挙する。各liftでlog(p)だけ加点する。重み和の上限をホストで検査する。

各依存関係で有理側の積が平方であることを厳密に確認する。代数側は A=f'(α)^2 * Π(a-bα) を Z[α] で計算する。p≡3 mod4 かつ f mod p が既約のpを選び、F_(p³)で平方根を得て、逆平方根のNewton/Hensel反復で係数を持ち上げる。中心化した候補Zについて **Z²=A in Z[α]** を厳密に検査した場合のみ、Z(m) と f'(m)*sqrt(ΠG) から平方合同を作る。さらに平方合同の一致と非自明gcdを検査する。指標列は平方根成功を保証しないため、平方根が見つからない依存関係は棄却する。

### 性能・制限

- GPUにはふるい、compact、ノルム、resieve、試し割り、残余分類、rho/ECM、結果compactを置いた。CPUは独立検証と後半工程。どちらがwall timeを支配するかは未計測。
- 64-bitノルムのchecked arithmeticが失敗した候補はCPUのcpp_intで再計算する。その残余が64-bitを超える場合は破棄する。GPU多limb算術、CGBN/warp分担は未実装。
- ECMはSuyama parametrizationによるMontgomery stage1のみ。有限試行・有限曲線で成功保証なし。未解決は数学的な不適格とは区別して集計する。GPUではrho失敗の残余をECMに渡すが、途中で得た部分分割は再利用せず元の残余から再探索する。
- タイル内のpoint gather、行単位event生成、CUBグローバルソート。小素数周期表・large-prime lattice walker・shared memory最適化・persistent kernel・stream overlap・CUDA Graphsは未実装。
- 候補ごとに各側64個の因子領域を確保するためVRAM消費が大きい。SoA/可変長factor bufferやstreaming reuseが今後必要。イベント数は1バッチ32Mを上限に停止。タイル幅・高さ・バッチで調整。
- 64-bit modular mulはoverflow-safe double-and-add（32-bit modulusは直接64-bit積）。高速Montgomery/Barrett limb multiplicationではない。
- GPUのresieveは整数素数を渡し、重複イベントは同じpでstripする（2回目以降の指数は0）。素イデアルIDは独立検証で(a,b,p)から復元する。完全な一般数体イデアル処理ではない。
- relation filteringはCPUの反復singleton + 重複除去、packed dense GF(2)消去。merge、block Lanczos/Wiedemann、分散行列は未実装。依存ベクトルは最大64個と16個のランダム結合を試す。
- Nの入力範囲は9以上10^36未満だが、これは型/探索の上限であり、その範囲を因数分解できる保証ではない。B<=20000、lp<=10^6、k<=8、タイル点数<=10^6、関係式<=10000等の意図的な上限がある。
- log閾値はヒューリスティック。prime-power打切りや丸め等で候補を落とし得る。`--all`はこの特定の棄却を無効にするが、有限領域・例外根・残余処理・平方根の失敗は残る。
- CPU/GPUの一致試験は検証手段であり、Leanの定理をCUDA機械実装まで精密化した形式証明ではない。

## 検証状況・資料

`TEST_RESULTS.txt` は実際に実行したCPUテストのログ。CUDA Toolkit、GPU、Bazel、Leanは生成環境に存在しなかったため、CUDA/Bazel/Leanの新規実行は行っていない。GPU環境で上記 `--audit` とCompute Sanitizerを最初に実行すること。

- NVIDIA CUDA 13.0 CCCL header migration: https://developer.nvidia.com/blog/whats-new-and-important-in-cuda-toolkit-13-0
- NVCC 13.0 architecture list: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-compiler-driver-nvcc/index.html
- CUB device primitives: https://nvidia.github.io/cccl/unstable/cub/api/device.html
- rules_cuda: https://github.com/bazel-contrib/rules_cuda/tree/v0.4.0
- Boost.Multiprecision: https://registry.bazel.build/modules/boost.multiprecision/1.90.0.bcr.1/
- rules_python: https://registry.bazel.build/modules/rules_python/1.9.3/
- 添付証明の一次資料一覧: `proofs/README.md`, `proofs/POSTPROCESS.md`。

### 0.2.4: Windows のパッチ適用
`.gitattributes` でパッチの LF を固定する。既存 checkout で CRLF の場合は ZIP 内のファイルで上書きする。公開タグの対象行を確認したが、Bazel ネイティブパッチ適用およびリリースアーカイブとの照合は未実施。
