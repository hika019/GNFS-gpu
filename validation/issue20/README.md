# #20 CPU参照の一時メモリ削減

2026-12-03 JST。`81a90fe`を基準にCPU参照のscore・rankとexact auditの判定配列を変更した。
GPUの結果をCPU oracleへ流用せず、64bit score、全FB合同式の独立列挙、Boost整数によるexact判定を維持する。

- `cpu_wide`は最大262,144点の部分領域を評価する。高さ1でも幅を分割する。
  座標は平行移動した部分領域で計算し、候補posは元の論理タイルへ戻す。検証seed・候補順序・shard形式は維持する。
- `collect_hits`の全点rankを最大262,144点のindexへ変更する。候補はpos昇順・重複なしを検査する。
  領域の境界をまたぐ合同式は64bit位置で区切り、各候補のhit順序を維持する。
- exact auditのgood配列はbyteから64bit wordのbitsetへ変更する。
  各wordを1 workerだけが更新するので、異なるbit間にもwrite raceはない。seedは元のposから求める。

16K×8Kの場合、score 2本は2 GiBから最大4 MiB、rankは512 MiBから最大1 MiBへ減る。
exactのgood配列は128 MiBから16 MiBになる。これは対象配列のサイズであり、プロセス全体のRAM上限ではない。
候補・残余の返り値、CPU finishでのhit出力、最終relation、FB等は別途必要。
特に全点候補となる入力の返り値はタイルの点数に依存する。hitのCSR化・返り値のstreamingは未実施の改善案として残るが、#20に明記された受入条件には含まれない。

## 旧oracleとの比較

`compare.py`は同じ論理タイル・同じ多項式・同じ既定seed/予算で旧新を交互に各3回実行する。
shardの時刻を含むfooterだけを除き、座標・因数証明書・順序・header、候補/reject/検証/exact件数を比較する。
各binaryのSHA-256、完全なコマンド、process wall、OSから得た子プロセスのlifetime peak working setをJSONへ保存する。
既存出力先への上書きは拒否する。

```powershell
bazel build //:gnfs_cpu //:gnfs_native
# 変更前バイナリを保存してから変更後をビルドする
python validation/issue20/compare.py --old out/issue20/baseline.exe --new bazel-bin/gnfs_cpu.exe --out out/issue20/compare --runs 3
```

旧CPU binaryのSHA-256: `bc0f3243a5c1ef98595dbea954c1f6ff546e8643894910b5b7d151737fdf62af`。
CPU参照コードは`98fad00`と同じ。`tests/advanced.py`には、そのdense oracleから得た4領域の証明書hashを固定し、CPU CIで再確認する。
対象は1024×513の端数band、262145×1の横分割、65×3のexact bitset末尾、1024×257のspecial-q。
追加の4096×2049領域でも、証明書・件数は旧新で一致した。

測定環境: Windows NT 10.0.26300.0、Intel64 Family 6 Model 165 Stepping 5、20 logical processors、Bazel 8.5.0、Bazel管理Python 3.12。
時間比較はCPU参照工程の診断であり、GPU収集全体の高速化を主張しない。

最終CPU binary SHA-256: `d7478ee862f5b41b7a92cb845e743f26692d2adac592a21ee85505b8866ac024`。
全テスト終了後に旧新交互・各3回を実行した最終結果は`results.json`。6領域36 runすべてで証明書・順序・件数が一致した。

| 領域 | verified | 旧 peak MB | 新 peak MB | 旧 process wall秒 中央値 [min,max] | 新 process wall秒 中央値 [min,max] |
|---|---:|---:|---:|---|---|
| 262145×1、全点ゲート | 9,507 | 57.65 | 38.57 | 0.367 [0.359,0.383] | 0.323 [0.309,0.333] |
| 4096×2049 | 124,198 | 676.05 | 658.26 | 7.800 [7.720,7.851] | 4.768 [4.671,4.823] |
| RSA-129、16384×1024、B=3000 | 0 | 274.61 | 10.37 | 2.190 [2.178,2.266] | 1.387 [1.384,1.393] |

MBは10^6 bytes、peakも各3回の中央値。RSA-129の条件は候補0件で、一時scoreの効果を切り分けたもの。
relation収集の収率・実運用時のGPU性能を示す値ではない。多数候補のケースでは返り値・検証のRAMが支配的になり、
一時配列の削減幅がプロセスpeakの削減幅になるわけではない。

## 検証

CPUとGPUの`advanced`は同じPython sourceを使うがexecution tagが異なるため、同時のBazel invocationでは
rules_pythonのprecompile出力が競合する。CPU対象とGPU対象を別invocationで実行する。

```powershell
bazel test //:advanced_cpu //:cpu_e2e //:wide_unit --test_output=errors --nocache_test_results --local_test_jobs=1
bazel test //:advanced_gpu --build_python_zip=false --test_env=GNFS_NVRTC_CACHE=C:/Users/hikar/develop/GNFS-gpu/out/issue20/gpu-cache --test_output=errors --nocache_test_results --local_test_jobs=1
bazel test //:entry_gpu --test_output=errors --nocache_test_results --local_test_jobs=1
```

最終コードのCPU CI 16件＋`nvrtc_smoke`の17件は、`--nocache_test_results --local_test_jobs=1`で全件成功した。
`advanced_cpu`には上記4つの旧oracle証明書fixtureを含む。
GPU検証には既存のprime power・projective・例外Entry・複数stream・chunk境界と、CPU/GPU候補・残余・hit証明書の独立比較を含む。
`entry_gpu`は成功。最終コードの`advanced_gpu`もcacheなしテスト実行で成功（52.1秒、NVRTC CUBIN cache使用）。
cache指定前の`advanced_gpu`は、子プロセスごとに同じdevice programを再コンパイルしていたため中断し、再実行した。
Linux実機でのRAM測定は未実施だが、所有者の指示によりLinux環境での計測はClose条件に含めない。
大タイル全域でのexact audit、全返り値のbounded-memory化は未実施。これらの追加実装案を必須条件にはせず、下記の受入条件の充足によりPR #62のマージ時に#20をCloseする。

## #20の受入条件と判定

- 独立検証の維持: CPUによる合同式の列挙・norm計算・exact判定を維持し、GPU auditが成功。
- 旧oracleとの全点小領域比較: `--all`の横分割領域と65×3のexact領域を含む旧新比較で証明書・順序・件数が一致。exactは79件すべて一致。
- 同一論理tileの差分: 6つの固定領域で元の座標・pos・seedを保ち、全36 runが一致。
- RAM peak・時間の計測: `results.json`に各runのbinary hash・コマンド・process wall・peak working setを記録。
- exact auditを無効化しない: bitset化後もexact判定を実行し、CPU/GPUテストが成功。

判定: 記載された受入条件を満たす。CSR化・streamingなど提案中の全方式の採用をCloseの追加条件にはしない。
