# #7 Entry/trial table reuse acceptance

PR #60で導入済みの実行中Entry共有について、#7の受入条件を測定で確認した。
基準はPR #64マージ後のmaster `d4e633bddbe5114b895feade1bd80f0fad1be5a3`。
今回のコード変更はhost側の構築回数・生成root数・resident mutex待ち/保持時間の記録と、そのparser・試験だけ。
cache方針、mutexの範囲/順序、CUDA同期、候補の計算は変えていない。

## 条件と再現

2026-12-03 JST、Windows 11、RTX 4090、driver 617.42、i9-10900KF。
RSA129固定poly、B=6M、lp=2^28、k=2、8192×4096、inflight=6。
共有ON/OFFを各3回交互に実行し、各組のwarmupを除外した（計33測定+11 warmup）。
NVRTCは全測定でhit、kernel timing/profileはOFF、CUDA cacheは無効、geometric dedupも無効。
全コマンド・環境・binary hash・各runの指標は `matrix.json` / `overhead.json` / `chunks.json`、集計は `summary.json`。
異なるq_tiles間では探索量が異なるため、同じ行のON/OFFだけを比較する。

```powershell
python validation/issue7/study.py --mode matrix --binary out/issue7/new/gnfs_native.exe --out out/issue7/matrix --rounds 3
python validation/issue7/study.py --mode overhead --binary out/issue7/new/gnfs_native.exe --baseline out/issue7/base/gnfs_native.exe --out out/issue7/overhead --rounds 3
python validation/issue7/study.py --mode chunks --binary out/issue7/new/gnfs_native.exe --out out/issue7/chunks --rounds 3
python validation/issue7/summarize.py validation/issue7
```

出力先は未作成のdirectoryを指定する。各 `results.json` を対応する `validation/issue7/{mode}.json` に保存して集計する。
baselineは上記masterからbuildし、finalはこのPRのsourceからbuildする。実行ファイルとrunfiles manifestを一緒に配置する。
baseline SHA-256: `85d1910848dfd8673e3e773dba02f4149d080bf40799286ceaa08905ffa61ce9`。
final SHA-256: `af740356faba49646f2c10f3468b09af02b140ff3978f82fbb1221a6ee03f6ca`。

## q_tiles=1/4/16

値は3回の中央値。時間はnative wall秒、lockはhost threadの合計ms、VRAMはpool reserved peak bytes。
hit率はhits/(hits+builds)でbypassを除く。q_tiles=1は共有index/eventを作らずbypassする。

| q_tiles / tiles | native OFF → ON | raw構築 OFF → ON | ON hit率 | 生成root OFF → ON |
|---|---:|---:|---:|---:|
| 1 / 220 | 1.03937 → 1.04545 | 440 → 440 | 対象外 | 181751680 → 181751680 |
| 4 / 880 | 3.51939 → 3.58453 | 1760 → 540 | 69.318% | 727006720 → 223057440 |
| 16 / 3520 | 13.2793 → 13.2186 | 7040 → 850 | 87.926% | 2908026880 → 351102080 |

| q_tiles | resident待ち OFF → ON ms | resident保持 OFF → ON ms | ON index待ち ms | reserved peak OFF → ON B |
|---|---:|---:|---:|---:|
| 1 | 133.586 → 131.867 | 140.584 → 145.108 | 0 | 1242849280 → 1242849280 |
| 4 | 137.334 → 27.110 | 414.945 → 161.815 | 56.285 | 1252007936 → 1252404224 |
| 16 | 175.953 → 36.936 | 1753.892 → 272.613 | 69.879 | 1252296704 → 1252688896 |

q_tiles=4は構築が減ってもnative中央値が約1.9%遅い。q_tiles=16の時間範囲はOFF 12.9802..14.0162秒、
ON 12.8302..13.3132秒で重なる。全体高速化やVRAM削減とは判定しない。
ON hit率の範囲はq_tiles=4で68.864..70.398%、16で87.344..88.153%。スケジュールで変動する。

## q_tiles=1の非退行と内部分割

q_tiles=1の長い対照は1760 tiles、q-max=1030000（上表の短領域と混ぜない）。
未計装masterとfinal ON/OFFを各3回交互に実行した。
native中央値 [min,max] はbaseline **7.57201 [7.43185,7.61705]秒**、
final ON **7.47797 [7.45177,7.50073]秒**、OFF **7.52457 [7.49466,7.53444]秒**。
共有hit/build/index待ち/共有peakは全て0、final raw構築は3520回。
全9測定で順序付きcertificate、H2D/D2H bytesが一致した。この条件では性能退行・計装による悪化は観測しない。

内部分割はq_tiles=1、8 logical tiles、`GNFS_CANDIDATE_CHUNK=4096`。
raw構築はOFF **288** → ON **32**（16 bypass + 16 shared build）、生成rootは118964736→13218304。
256 hits / (256 hits + 16 shared builds) = **94.118%**。raw構築の削減率は88.9%で、hit率とは分母が異なる。
resident待ちは325.043→162.233 ms、保持は190.648→89.637 ms、ON index待ちは156.507 ms。
native中央値は0.436322→0.411835秒だが、process wallは1.52838→1.59114秒であり、起動込みの高速化は主張しない。
reserved peakは**2034592768→2135655424 B（+101062656 B）**。内部分割でのVRAM増加も記録する。
共有record peakは101160960 Bで、全体の追加reserved量と同義ではない。

## 指標の意味・正確さ・判定

- `builds`は共有recordのmiss、`bypass`は非共有構築、`raw_builds`は完了したraw構築の合計（分割前の親の試行も含む）。
  全runで `raw_builds == builds + bypass`。`generated_roots`はmake_entriesに渡す有効root数nb+nxの合計で、padding thread数ではない。
- `lock_wait_ns`は共有index待ち。`resident_lock_calls`はraw構築に加えてFB preflightも含む。
  `resident_wait_ns`/`resident_hold_ns`は既存のmutex区間のhost経過時間で、保持には元からあるGPU待ちも含む。
  thread間の合計・入れ子区間なので、wallへ加算したりcritical pathの割合と見なしたりしない。追加CUDA同期はない。
- 共有`peak_bytes`はimmutable recordのpool丸め後のbuffer量。privateなtile originや他のGPU bufferを含まず、全体reserved VRAMとは別。
  全runで終了時`live_bytes=0`。poolの予約メモリがdriverへ返ったという意味ではない。
- 同じ探索領域の全ON/OFF/baselineで順序付きcertificateとunique relation集合が一致した。
  CPU参照の `--audit --exact-audit` は既存の45条件（q_tiles=1/4/16、dense modes、複数stream、強制分割、例外表overflow）で確認した。

最終sourceで次の3件をtest cacheなし・直列で実行し、全PASS:

```powershell
bazel test //:bench_unit //:inflight_gpu //:advanced_gpu --build_python_zip=false --test_env=GNFS_NVRTC_CACHE=C:/Users/hikar/develop/GNFS-gpu/out/issue7/cache --test_output=errors --nocache_test_results --local_test_jobs=1
```

bench_unit 8.2秒、inflight_gpu 101.3秒（45条件）、advanced_gpu 31.0秒。
parserは2^53を超える整数と旧形式のログも試験する。event依存・reader寿命・pool返却はPR #60の方式を維持する。

#7の受入条件（q_tiles=1/4/16と内部分割のhit率、生成回数、host lock待ち、VRAMの比較、およびq_tiles=1の非退行確認）を満たす。
完了済みqの永続LRU、batch inversion、resident lock範囲縮小は任意の改善案で、追加のClose条件にしない。
Linuxでの計測は所有者の指示によりClose条件に含めない。Linuxでの性能はこのWindows計測から推定しない。
