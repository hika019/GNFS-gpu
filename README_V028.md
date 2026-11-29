# GNFS CUDA v0.2.8 — 任意精度ノルム / NVRTC / Driver API

研究用GNFS実装。入力を36桁に制限する検査を廃止し、CPUの任意精度整数とGPUの動的32-bit limb配列を使用する。RSA-129以上の整数も入力・探索できる設計だが、**RSA-129以上の因数分解完走は未検証**。本版は実用規模GNFSを完成させたものではない。

## ビルドとテスト

Windows x64 / Linux x64・ARM64を想定。Bazel 8.5.0（Bazelisk推奨）とNVIDIA Driverが必要。LLVM/MinGWまたはLinux toolchain、Boost、Python、NVRTC 13.0.88（CUDA 13.0.2）はBazelが取得する。MSVC、nvcc、システムのCUDA Toolkitは不要。NVIDIA DLL自体がVC Redistributableを要求する場合はある。v0.2.7で成立したNVRTC DLLロード方式を維持している。

```sh
bazel test //:unit //:wide_unit //:cpu_e2e //:scale_cpu --test_output=all
bazel test //:nvrtc_smoke --test_output=all
bazel test //:gpu_e2e --test_output=all
bazel test //:scale_gpu --test_output=all
bazel run //:gnfs -- 100160063 --B 100 --lp 300 --audit
```

GPUはデバイス0からCompute Capabilityを検出する。旧`--config=ada`等は互換用で不要。CPU専用バイナリは `bazel run //:gnfs_cpu -- 100160063 --cpu`。新しいGPUコードは実機・NVRTC未検証。`nvrtc_smoke`でまず実デバイスソースのコンパイルを切り分ける。

## RSA-129を使う

探索計画（多項式・limb幅を計算するが、ふるいも因数分解も行わない）：

```sh
bazel run //:gnfs -- 114381625757888867669235779976146612010218296721242362562561842935706935245733897830597123563958705058989075147599290026879543541 --plan
```

GPUで1タイルを試す（**完走用パラメータではない**）：

```sh
bazel run //:gnfs -- 114381625757888867669235779976146612010218296721242362562561842935706935245733897830597123563958705058989075147599290026879543541 --tiles 1 --audit
```

探索パラメータを指定する例（RSA-129向け最適値ではなく探索の出発点）：

```sh
bazel run //:gnfs -- 114381625757888867669235779976146612010218296721242362562561842935706935245733897830597123563958705058989075147599290026879543541 --B 50000 --lp 1000000 --degree 5 --width 2048 --height 128 --q-min 50021 --q-max 60000 --q-tiles 16 --tiles 100 --checkpoint rsa129.journal
```

長時間探索時はチェックポイントを**絶対パス**で指定することを推奨する。次回は同じ設定で `--tiles` を増やすか `--tiles 0` として再開する。`--tiles` は開始からの累計上限で、`0` はタイル数に制限を置かない（special-q範囲指定時は範囲の終端で停止）。終了コード1は探索予算内で非自明因数を得られなかった状態であり、入力桁数による拒否とは異なる。成功時は `factor p q`、内部エラーは終了コード2。

## v0.2.8 の設計

- 入力・多項式係数・m・CPUノルム・平方根はBoost cpp_int。固定36桁上限、固定3次多項式、固定10000 Relation上限を現行パスから削除。
- 次数は入力ビット数から3/5/7/9を選ぶ初期ヒューリスティック。`--degree`で任意の奇数次数（3以上、型・メモリの制約内）を指定できる。base-mのモニック多項式と既約性の証人（inert prime）を探索。選択予算内に発見できなければ失敗する。Murphy Eやskew最適化、一般の非モニック多項式は未対応。
- GPUノルムはタイルの座標上界 M と係数から絶対値上界を計算し、必要なlimb数をタイルごとに決める。項ごとの正負の絶対値和を別々に計算するため、中間値の上界も含む。CPU参照と同じlimb演算。オーバーフローはエラーとして検出する。
- 小法は点ごとのgather、大法は合同式のヒット列挙と64-bit整数atomic加算。全イベントのbitonic sortを廃止。
- 128-thread block内Blelloch exclusive scanとブロック和の再帰scan。旧グローバルHillis–Steele scanを置換。計算量は O(n log n) から O(n) work に改善（GPU上の実測速度は未測定）。
- 有理側ノルム・閾値で棄却できる点について代数側ノルムを評価しない。一般化されたノルム演算で32-bit scalar multiplyの高速経路と高位ゼロlimbの除外（除算・剰余）を追加。
- Compactした候補に対してresieveのヒット数を計数し、scanでCSR領域を割り当て、atomicでprimeを格納。候補×全因子基底の二重ループやイベントのソートを省く。
- 残余は両側で lp^k 以下かを厳密に検査してcompact。64-bit以内の残余はGPU Miller–Rabin、Pollard rho、ECM stage 1で処理。k=2かつlpがuint32であれば上界lp²は64-bitに収まるため、大きなNでもノルム幅と残余幅は別に扱える。GPUが未解決の残余または64-bit超の残余はCPUに渡す。64-bit超のCPU経路は多倍長Pollard rho（多倍長ECM未実装）。CPUで素数性・因子の積・素イデアル根・平方合同を再検証し、誤った因数を返さないようにする。
- GPU allocation失敗（CUDA_ERROR_OUT_OF_MEMORY）時は論理タイルを行方向、必要なら列方向に二分し、再実行する。使い終わった大きなバッファも早期解放する。ただし因子基底や1点に必要なメモリが不足する場合はエラー。ホストRAMの使用量は別途制約を受ける。
- CPU factor baseの素数列挙は分割エラトステネス篩、CPUのresieveも候補のrankからヒットを収集。GPU結果の独立した因子検証を維持する。
- Filteringはincidence listとsingleton queueで実施（繰り返し全行走査を削減）。列IDを整数化し疎なGF(2)行消去を実行。平方根前の積を平衡product treeで計算。
- p-adic liftingによる奇数次数の数体平方根、最後の平方合同とGCDの検査。inert primeを必要とする保守的な方式であり、一般的な大規模NFS平方根の代替ではない。
- Special-qの単一指定と範囲指定、タイル単位の追記ジャーナル。最終行が途中で切れた場合は復旧する。設定の不一致を検出する。ジャーナルはディスク保存されるが再開時に全RelationをRAMへ読み込むため、外部記憶型のfilteringではない。プロセス同時書き込み・電源断耐久性・チェックサム・敵対的変更への保護は未実装。旧版のジャーナルとは互換性なし。

## パラメータ

| 引数 | 意味 |
|---|---|
| `--plan` | 入力検証・多項式選択・初期タイルのノルム幅の表示のみ |
| `--degree` | 奇数次数（3以上） |
| `--poly c0,c1,...,c(d-1),m` | モニック多項式を手動指定（f(m)=Nの検証あり） |
| `--poly-attempts` | 多項式選択の試行予算（2000） |
| `--poly-primes` | inert prime証人の探索予算（64） |
| `--B`, `--lp`, `--k` | 因子基底・large prime上限・個数（k=2） |
| `--power` | 素数冪リフトの法の上限（指定なしはmax(4096,B)） |
| `--width`, `--height` | 論理タイル幅・高さ |
| `--tiles` | 累計探索タイル数。0=無制限 |
| `--q` | 単一special-q。0=通常格子 |
| `--q-min`, `--q-max`, `--q-tiles` | special-q範囲、各q/rootに対する行タイル数 |
| `--small`, `--batch` | GPU small-prime gather上限（32）、score launchのentry単位（4096） |
| `--rho`, `--curves`, `--ecm-b1` | 残余因数分解の探索予算 |
| `--chars` | 二次指標数（16） |
| `--slack`, `--all` | 候補閾値余裕、または閾値を無視 |
| `--checkpoint` | 追記式ジャーナルのパス |
| `--la-every` | 線形代数の実行間隔（0=最後のみ） |
| `--dependencies` | 試す依存関係数（64、0=上限なし） |
| `--cpu`, `--audit` | CPU参照 / GPUとCPUのcompact後の残余・候補座標を照合 |

初期設定はヒューリスティックであり、大規模GNFSの最適化済み設定ではない。小さいNではB=100、lp=1000、256×32、12タイル。426-bit入力ではB=50000、lp=1000000、1024×128、100タイル。探索の完全性は保証しない。`--audit`は性能測定時には外す。

ログの `limbs` は当該論理タイルの幅、`residual_candidates` は lp^k 判定後の候補、`gpu_cofactor_sides` はGPUが因子証明書を返した側の数、`cpu_cofactor_sides` はCPU経路の側の数（CPUモードではすべて）。`verified` は厳密検証を通過した新規Relation数。`backend_seconds` はタイルのバックエンド実行時間（最初のGPUタイルではNVRTC初期化も含む）、`audit_verify_seconds` はCPU audit・証明書検証・ジャーナル書き込み等の時間。GPUカーネルだけの計測ではない。

## 残っている制約（重要）

1. 入力に固定の10進桁数制限はないが、物理メモリ・整数ライブラリの表現・処理時間に制約される。
2. B、lp、special-q、素数冪はuint32。格子座標はint64。タイル点数は32-bit添字と両側scanのため INT_MAX/2 未満。GPU内部のlimb数はuint32で、ホストで容量を検査する。これらは明示的な型制約であり、Nの固定桁数制限とは別。
3. 非モニック/偶数次数/高度な多項式選択、ramified prime処理、Franke–Kleinjung walker、高性能な多倍長GPU Montgomery/ECM stage 2、外部記憶型filtering、GPU Block Wiedemann、分散・multi-GPU、永続NVRTCキャッシュは未実装。とくに線形代数・平方根が本格的な大規模処理のボトルネックになり得る。
4. GPUノルムのlimb配列はスレッドごとであり、warp協調多倍長算術やSoA配置への最適化は今後の課題。GPUが全工程の支配的な時間を占めるか、既存のGNFSより速いかは未測定。
5. Leanの添付証明は参照仕様として保持しているが、本版の新しいlimb演算、atomic CSR、階層scan、平方根、チェックポイントを形式証明したわけではない。CPUの厳密検証とテストは形式証明の代替ではない。

## 検証範囲

`TEST_RESULTS.txt` と `test_logs/` を参照。LinuxでGCC直接ビルド、CPU単体・任意精度演算・7件の因数分解・RSA-129/512/1024/2048/4096-bitのplanと1タイル試験・ジャーナル再開・UBSanを実施。Bazel・Windows・NVRTC・GPU実機および性能測定は本版では未実施。ユーザーがv0.2.7で実行成功した基盤を変更していないが、新GPUカーネルは新たな実機検証が必要。

`tools/generate_device.py` は `src/core.hpp`, `src/limbs.hpp`, `src/wide_device.cuh` から `src/device_source.hpp` を生成する。生成済みファイルを収録しているためBazelビルド前にPythonを手動起動する必要はない。`src/main_legacy.cpp`, `src/gpu_legacy.cu` は旧版の参照用で現行Bazelターゲットには含まれない。`ALGORITHM_LEGACY.md` / `README_V027.md` は旧版資料。
