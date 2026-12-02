# 順5c: resieveの固定slot廃止と重複走査の削減（#15・#4、2026-12-02 JST）

## #15の追加修正（2026-12-03 JST、f45abf6からの作業差分）

7d502d7のGPU chunk分割に加え、`--audit`のCPU参照も分割する。従来はGPU側が分割しても、
CPU参照のscore・norm・rank・hit配列と証明書比較用のコピーは論理タイル全体を一度に保持していた。
現在は最大262,144点（`GNFS_CANDIDATE_CHUNK`が小さければその値）の参照chunkごとに、
候補座標・順序・残余・hit集合をGPUのCSRと直接比較する。行分割と1行内の列分割の両方で
論理タイルの座標へ戻して照合し、棄却数も全chunkの合計で比較する。
参照の作業領域が制限されるのであり、GPU結果のhost側バッチや関係式の出力サイズは別である。
`audit_reference chunks=... points_peak=... point_limit=...`で実際の上限を確認できる。

filter後のCSRも、filter前のhit数分を予約する代わりに、scan終端の実hit数を読み取り、
checked capacityで必要分だけ確保する。これは両sideそれぞれに短いD2H同期を追加するため、
以前の速度測定はこの差分の性能を保証しない。

以下の測定・完了判定は各節に記載した過去コミットのもの。特に「全領域audit未実行」は、
CPU参照の作業領域を制限した後でも、全領域を実測していなければ未実行のままとする。

再現は `executed/issue15-audit.ps1`（`bazel build //:gnfs_native`後）。既定はS3の1タイル、
`-All -Height 512 -Output out/step5c/issue15-all-audit`でGPU分割も発生する4,194,304点の
`--all --audit`を測る。出力先は新規ディレクトリを指定し、既存の結果は上書きしない。

回帰試験: `bazel test //:fused_gpu //:nvrtc_smoke //:cpu_e2e //:wide_unit //:advanced_unit --test_output=errors`
は5件とも成功。`fused_gpu`では8点・64点上限のaudit chunkをログで検証し、行分割と列分割、
`--all --audit`、32/64bit CSR、queue境界、filter後の実hit数減少を含む変種間で結果一致を確認した。

実測は `issue15-audit.json`（同一バイナリSHA-256 `2e866252…`）に保存した。
S3の1タイル（33,554,432点）の`--audit`はCPU参照128 chunk、各262,144点で完了。
RSS peakは348,823,552 B（過去の7d502d7は854,790,144 B）、GPU requested peakは163,030,668 B。
過去の145件の関係式・証明書と順序まで一致した（shard末尾の所要時間は比較から除外）。
4,194,304点の`--all --audit`もCPU参照16 chunkで成功し、RSS peak 220,512,256 B、
GPU requested/reserved peak 341,592,708 / 543,281,920 B、64件を検証した。
比較元は別の過去runなので性能A/Bではない。全領域のauditは未実行。

## 追補2: #4の完了条件の最終確認（最終コード7b032bf、2026-12-03 JST）

コードは7b032bf（`//:gnfs_native` SHA-256 `2e866252…`、`out/step5c/final3`）のまま変更していない。比較の基準は
origin/master f645603（`5ec7ec5d…`、`out/step5c/base`）。代案の試作（下のC・D）は別バイナリ
（`executed/proto-tree-walk-recip.diff`、SHA-256 `d960669a…`）で測り、最終コードには入れていない。
すべて同じセッションで測った。背景アプリは停止していない。TDR・電力・clockは変更していない。
GPU時間はこの追補で2,895秒（約48.3分）（`gpu-time.csv`の`r4:`行。中断なし）。

### A. 最終コードでのテストとexact audit

- Bazelのcacheを使わず（`--nocache_test_results`）、最終コードで実行した。CPU CIの16件、`//:nvrtc_smoke`、`//:gnfs`のbuildは成功。
  GPUは1件ずつ（`--local_test_jobs=1`）実行し、すべて成功した: `//:advanced_gpu`（787.4秒、`--exact-audit`、prime power・projective・special-q）、`//:gpu_e2e`（172.5秒）、`//:fused_gpu`（46.9秒）、`//:nvrtc_smoke`（18.2秒）。ソースは7b032bfのまま（`git status`で`src/`に差分なし）。
- 実サイズのS3 1タイル（8192×4096、q 1000000..1003000、q-tiles 8、tile 0）の`--exact-audit`を
  `executed/exact_audit.py`で600秒の枠を付けて実行した。**完了しなかった**。停止時点（600.08秒）でRSS peak 185,372,672 B、
  GPUのメモリ使用はデバイス全体で2,611 MiB（開始前2,042 MiB、他のアプリを含む）、プロセスのCPU時間11,702秒（約19.5スレッド）。
  `--exact-audit`は途中経過を出さないため、進み具合は同じ幾何の8行（65,536点）を完走させて測った（42.6秒、host 20.96秒、
  CPU 327.8秒、exact=1・backend=1・both=1）。CPU 327.8秒/65,536点から全タイル（33,554,432点）は約168,000 CPU秒で、
  約19.5スレッドなら約2.4時間（見積もり）。枠の600秒は全体の約7%に当たる。GPUは最初の数秒しか使わないCPU律速の処理で、
  実行できないわけではないが、この回のGPU予算（60分）と枠の指定を超えるため完走していない。
  完走させる場合: `py -I validation/step5c/executed/exact_audit.py out/step5c/final3/gnfs_native.exe out/step5c/exact-full 4096 0`。
  prime power・projective・special-qを含むexact auditの比較は、`//:advanced_gpu`と`//:fused_gpu`（小領域）で行った。

### B. dense判定のコスト（最終ビルド対master）

nsysは100タイル（S3 tile 800〜899、16K tile 200〜299）、warm CUBIN cache、各窓1回。値は100タイルでのkernel時間（ms）。
全14窓で関係のshardはmasterの参照と一致（不一致0）。同じkernelでも窓ごとに±3%程度ばらつく（stripの同一kernelが15.7〜16.5 ms）。
`executed/nsysall.sh`、`nsys-dense-r4.json`、`nsys-r4/`。

| 領域 | 版 | dense判定 | strip | resieve工程 | GPU busy ms/タイル |
|---|---|---:|---:|---:|---:|
| S3 | master | trial_hits 13.49 | 19.05 | 221.1 | 3.875 |
| S3 | 最終 | dense_rows 8.74＋dense_prep 1.23＋trial_hits 1.66＝**11.63** | 15.92 | 118.1 | 3.335 |
| 16K | master | trial_hits 81.90 | 31.21 | 762.8 | 13.136 |
| 16K | 最終 | dense_rows 34.62＋dense_prep 3.19＋trial_hits 2.92＝**40.73** | 28.03 | 322.3 | 10.765 |

追補の以前の記述（S3 13.75→8.65 ms）はdense_prepと残りのtrial_hitsを含んでいなかった。全部含めるとS3は13.49→11.63 ms（−14%）、
16Kは81.90→40.73 ms（−50%）。同じバイナリで試し割り（`GNFS_RESIEVE_COORD=0`）にすると、S3 14.03 ms、16K 77.50 msだった。

ncu（Nsight Compute 2026.3.1、S3の先頭3タイル、kernelごとに別のrunで実行、clock固定なし、replayごとにcacheをflush）。
kernelをserializeするのでwall時間には使わない。`executed/ncu2.sh`、`ncu-summary-r4.json`、`ncu-r4/*.csv`。3タイルの合計
（stallは各launchの`warp_issue_stalled_*_per_warp_active`の範囲、%）:

| side | 版・kernel | kernel時間 µs | warp命令 M | DRAM read MB | achieved occupancy | long scoreboard | wait | math pipe |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | master trial_hits（1,028素数） | 307.8 | 253.7 | 5.23 | 74.6〜90.9% | 5〜8 | 21〜25 | 21〜22 |
| 0 | 最終 dense_rows（1,028根） | 136.8 | 93.6 | 6.31 | 77.7〜90.8% | 29〜42 | 19〜22 | 3〜6 |
| 1 | master trial_hits（673素数） | 326.3 | 265.6 | 5.99 | 74.4〜88.5% | 4〜6 | 22〜24 | 23〜24 |
| 1 | 最終 dense_rows（1,123根） | 169.3 | 127.2 | 6.66 | 76.9〜90.0% | 16〜31 | 22〜23 | 7〜13 |
| 1 | 最終 trial_hits（1素数、q） | 28.5 | 19.1 | 3.93 | 67.8〜83.0% | 27〜33 | 22 | 11〜12 |

DRAM readは数MBで、kernel時間（100〜300 µs）に対し帯域（約1 TB/s）で数µs分にすぎず、dense判定は帯域律速ではない。
cacheをflushした初回アクセス分なので、最終は根の表の分だけmasterよりわずかに多い。masterは多倍長のBarrett剰余の命令とmath pipe、
最終は根の表の読み（long scoreboard）が主なstall。achieved occupancyはどちらも75〜91%。
候補1個・根1個あたりのwarp命令×32（thread命令に相当）は、masterでside 0が約125、side 1が約198、最終で48〜65。

**side 1のdense判定は数が増え、コストは下がった**: masterの試し割りは673素数（1候補あたり673回の多倍長剰余）、最終は行合同式が
1,123根＋試し割り1素数＝1,124回（16Kは1,227→2,038＋1）。判定の数は増えたが、1回あたりの命令が約198→約64に下がり、
side 1のdense kernel（dense_rows＋trial_hits）はncuで326.3→197.8 µs（−39%）、warp命令は265.6→146.3 M（−45%）。
side 0は判定数が同じ（1,028）でkernelが307.8→136.8 µs（−56%）。nsys（両side合計、dense_prepを含む）ではS3 −14%、16K −50%。
このPRは判定数の削減ではなく、判定1回のコストの削減である。

wallの交互A/B（同じセッション、master対最終、各7回、順序AB・BA交互、warm cache、event計測off、inflight 6、
`ab-runs-r4.csv`、`ab-summary-r4.json`、`ab-significance-r4.json`。pは中央値の差の並べ替え検定の両側）:

| 領域 | 指標 | master 中央値 [min,max] | 最終 中央値 [min,max] | 比 | p | 範囲 |
|---|---|---:|---:|---:|---:|---|
| S3 | native wall 秒 | 7.141 [7.044, 7.682] | 6.999 [6.466, 7.541] | 0.980 | 0.289 | 重なる |
| S3 | process wall 秒 | 8.218 [8.185, 8.792] | 8.119 [7.577, 8.667] | 0.988 | 0.289 | 重なる |
| 16K | native wall 秒 | 6.128 [6.061, 6.550] | 5.200 [5.071, 5.276] | 0.849 | 0.012 | 重ならない |
| 16K | process wall 秒 | 7.357 [7.186, 7.677] | 6.318 [6.164, 6.482] | 0.859 | 0.012 | 重ならない |

**S3では最終版のend-to-endの差は有意ではない**（中央値は2%短いが、範囲が重なりp=0.29）。16Kは15%短く有意。
dense判定だけを分けるため、同じバイナリで`GNFS_RESIEVE_COORD=0`（試し割り）と既定（行合同式）を交互に各7回測った
（`executed/abenvn.sh`、`dense-ab-r4-summary.json`、`dense-ab-r4-runs.csv`。CSVのbaseが試し割り、rowが行合同式）:
S3 6.455 [6.410, 7.359] → 6.745 [6.407, 7.318]秒（p=0.15、差なし。中央値は+4.5%だが最小値は同じで、外れ値の有無の差）、
16K 5.322 [5.292, 5.395] → 5.174 [5.127, 5.197]秒（−2.8%、p=0.012、範囲は重ならない）。
S3でdense判定が使うのはGPU busy 3.4 ms/タイルのうち約0.13 ms（約4%）で、dense判定を無料にしても上限は約4%。これは測定のばらつき
（3〜5%）と同程度で、実際に節約した約0.02 ms/タイル（busyの約0.6%）はend-to-endでは測れない。
したがって「コスト削減」は、dense kernelでは測定できた（S3 −14%、16K −50%、ncuで−39〜−56%）が、end-to-endでは16Kだけで確認でき、
S3では確認できなかった。

### C. issueの3つの代案（試作と測定）

issueの3方式のうち、座標合同式は行合同式（採用）と(a,b)合同式（`GNFS_RESIEVE_COORD=1`）、残りの2つを試作した
（`executed/proto-tree-walk-recip.diff`、`GNFS_RESIEVE_COORD=3`と`4`。最終コードには入れていない）。どちらも結果は同じ候補・同じ関係に
なる（S3の220タイルで一意7,988件、証明書が一致）が、遅い。nsysの同じ100タイル窓（kernel時間 ms）:

| 方式 | S3 | 16K | 判定 |
|---|---:|---:|---|
| 試し割り（master、`COORD=0`） | 13.49 / 14.03 | 81.90 / 77.50 | 基準 |
| 行合同式（採用、`COORD=2`） | 11.63（8.74＋1.23＋1.66） | 40.73 | 採用 |
| (a,b)合同式（`COORD=1`） | 14.29（13.16＋1.13） | 83.27（80.08＋3.19） | 遅く不採用 |
| 候補行のsparse intersection（`COORD=3`） | walk 633.5（最終のwalkは19.3、増分614） | walk 1,787.3（最終48.5、増分1,739） | dense判定の約53倍・約43倍遅く不採用 |
| batch remainder tree（`COORD=4`） | 21.08 | 116.57 | 試し割りより遅く不採用 |

- **候補行のsparse intersection**（各dense根について、その行の等差数列を歩いて候補bitmapと突き合わせる）: dense根は法がw未満なので、
  根1個が1行に約w/p個の格子点を持つ。タイルで歩く点の数は w×h×Σ1/mod ≈ 33.5M×約2.9（1 side、素数の逆数和に素数冪を足した見積もり）で
  約1億点。候補が1個ずつ根を調べる方式は候補数×根数＝約7,300×1,123＝約820万回で、12倍違う。行ごとに「歩く」か「候補を調べる」かの
  小さい方を選ぶ混合でも、候補は1行に平均1.78個なので歩く方が安いのはp>w/1.78の根だけで、全4,096行×全根の組を触る固定費もかかる。
  試作（既存の`walk`kernelをdense groupにも使い、side 0はbucket走査に加えてdense groupを歩く）の測定は上表のとおり
  （resieve工程はS3 118→766 ms、16K 322→2,132 ms）。
  正確さの条件: 根集合が完全であること（projective根、p|主係数の素数、素数冪の根、divisor>1の根を含む）。素数冪の根はpの根と
  重複して同じ素数を2回記録し得る（stripが全冪を除くので無害）。special-qはskip entryとして別に試し割りへ入れる。
- **batch remainder tree**: 素数の積が2^32未満になる組（S3で約2.3素数/組）にまとめ、候補のnormを組ごとに1回だけ剰余し、
  その剰余を各素数で調べる2段。normは約190 bitなので、積がnorm以上の節ではN mod P = Nとなり何も削れず、
  64 bit以上の節は多倍長の剰余が要る。32 bitの節（2段）が最良で、これを試作した。ncuの合計はkernel時間がside 0 479 µs・side 1 458 µsで
  試し割りの1.56倍・1.40倍、warp命令は404 M・379 M（試し割り254 M・266 M）。組内のlaneの分岐、素数ごとの64 bit mulhi、組表の読みが
  剰余の削減を上回った。正確さの条件: **根集合は不要**（normを実際に割る素数を調べるので、projective根、素数冪、special-qも、
  素数のリストに入っていれば取りこぼさない）。ただしnormの読みと、全dense素数のリストが要る。
- 行合同式は判定1回の命令が最小（48〜65）で、normをほとんど読まない（divisor>1の根だけ）。上の3つは、これを上回る条件を測定で示せなかった。

### D. reciprocalをfactor-base metadataに持つ変種（試作と測定）

stripの`~U(0)/p`（64 bit除算）を、素数で引く事前計算表`inv[p]`（`GNFS_STRIP_RECIP=1`、`wide_strip_tab`、6,291,456要素×8 B＝50.3 MiBを一度だけ作る）
の読みに置き換えた。pが表の範囲を超えるときは従来の除算に戻る。結果は同一（S3 220タイルで証明書一致）。

| 項目 | 最終（除算） | 変種（表） |
|---|---:|---:|
| strip kernel S3（nsys、100タイル） | 15.92 ms | 17.62 ms（+10.7%） |
| strip kernel 16K（同） | 28.03 ms | 28.27 ms（+0.9%） |
| ncu kernel時間（S3先頭3タイル、side 0 / side 1） | 71.5 / 193.7 µs | 71.2 / 188.4 µs |
| ncu warp命令（同） | 10.91 / 38.01 M | 10.02 / 36.44 M（−8% / −4%） |
| ncu DRAM read（同） | 4.44 / 6.44 MB | 9.79 / 14.27 MB（約2.2倍） |
| 追加VRAM | 0 | 50.3 MiB |

除算は律速ではなく（命令は4〜8%減るがstallはlong scoreboardとwaitで、kernel時間は変わらない）、表の読みでDRAM readが約2.2倍になり、
nsysではS3が遅くなった。**採用しない**。正確さの条件: 表は`~U(0)/p`そのものなので結果は変わらない（pが範囲外なら除算に戻る）。
以前の「stripで除算を2回にする」実験（`diag4`）とは別の変種で、今回が「事前計算して持つ」案そのもの。

### E. 候補ごとの指標（最終コード、GNFS_PROFILE、S3 220タイル / 16K 56タイル、side別）

`resieve-metrics-7b032bf.json`、`experiments-7b032bf.csv`（`COORD=0`の同じ区間も`final3coord0-*`として含む）。値は平均（p95、max）。

| 指標 | S3 side 0 | S3 side 1 | 16K side 0 | 16K side 1 |
|---|---|---|---|---|
| root walk（sparse根/候補） | 0 | 115.6 | 0 | 14.7 |
| walkした格子点/候補 | 0 | 5,252 | 0 | 2,296 |
| bucket record走査/候補 | 4.74 | 0 | 3.75 | 0 |
| dense判定の数（master: trial素数 → 最終: 合同式の根＋trial素数） | 1,028 → 1,028＋0 | **673 → 1,123＋1（1,124）** | 1,900 → 1,900＋0 | **1,227 → 2,038＋1（2,039）** |
| hit数（平均/p95/max） | 4.47 / 7 / 13 | 10.43 / 13 / 22 | 4.47 / 7 / 13 | 10.38 / 13 / 21 |
| dense素数のhit/候補 | 2.84 | 7.14 | 3.02 | 7.43 |
| resieve fallback（作り直し） | 0 | 0 | 0 | 0 |
| 重複hitの率 | 0.145% | 0.208% | 0.101% | 0.139% |
| slot充填率 / queue peak（タイル） | 28.0% / 0 | 65.2% / 10 | 27.9% / 0 | 64.9% / 22 |

残余の一致: hostは公開する全証明書でGPU残余とCPUの再計算を照合し、不一致なら例外にする。全28 A/B run、dense A/Bの28 run、
全profile runが完走し、証明書がmasterと一致した。`--audit`（CPUの全点参照）はS3の1タイルで同じバイナリ（`2e866252…`）が145件の関係式・
証明書を順序まで一致させた（`issue15-audit.json`）。16Kも1タイル（16384×8192、tile 0、1.34億点）を`--audit`で完走した（`executed/exact_audit.py`、362.8秒、RSS peak 184,279,040 B、GPU requested peak 478,484,068 B・reserved 782,853,376 B、残余候補25,689、検証した関係式282件、終了コード0、`audit-k16.json`）。その関係式のshardはmasterの参照shardと一致した。

side 1のdense判定は**数が673→1,124に増えた**（16Kは1,227→2,039）。kernel時間が下がったのは、1回あたりの命令数が約198→約64に下がり、
normをほとんど読まないため（Bの表）で、判定数の削減ではない。

### F. 等価性

- S3（一意64,153、証明書 b7f0b222…）と16K（一意89,485、証明書 f7c29295…）: master対最終の交互A/B 28 runと、
  試し割り対行合同式の28 runの全部で、関係集合と証明書が一致。nsysの14窓もshard不一致0。
- 128 bit fixture（`validation/step4/wide128.*`、`executed/wide128.sh`）: master・最終とも `2,1:8000000b,80000407,800007d1,4000e58bb:25`。
- 試作（COORD=3・4、STRIP_RECIP=1）もS3の220タイルで証明書が一致（採用していない）。
- この追補でコードは変更していないので、追加の等価性の確認は不要。

### 判定と残り

- 採用は行合同式のみ。ほかの案（(a,b)合同式、候補行のsparse intersection、batch remainder tree、FBのreciprocal）は測定して不採用。
- **残り（未達）**: (1) 実サイズのS3タイルの`--exact-audit`の完走（約2.4時間のCPU見積もり、600秒の枠では約7%）、
  (2) S3のend-to-end wallの改善（確認できず。dense判定の寄与はGPU busyの約4%以下）。

## 初回測定（cc0e8e4）

RTX 4090 / WDDM / driver 617.42、NVRTC 13.0.2、Bazel。比較は同じセッション内で
base（origin/master `f645603` の `//:gnfs_native`、SHA-256 5ec7ec5d…。順5bのnewと同じ）と
final（commit cc0e8e4、SHA-256 ebd3a9eb…）を交互に実行した。warm CUBIN cache、CUDA driver disk cache無効、
event計測off、GNFS_PROFILE無効、inflight 6（既定）。背景アプリは停止していない。
TDR・電力上限・clockは変更していない。来歴は `manifest.json`。

## 追補: #15・#4の完了条件の再実施（2026-12-03 JST）

所有者の指示で、#15・#4のタイトルと受入条件を一つずつ満たし、確かめ直した。コードはcommit 7d502d7
（`//:gnfs_native` SHA-256 1685e5a0…）。比較の基準は前と同じmaster f645603（5ec7ec5d…）。
この節が下の「受入条件との対応（厳しめに判定）」より新しい判断である。

### 変更内容（7d502d7）

1. **slotとCSRを同時に持たない（#15）**: CSRをinline slotのバッファの中に作る。countのscanでoffsetを作り、
   全候補で off[j] ≤ j×S（`csr_fits`）なら、候補jのinline hitをslot j×Sからoff[j]へその場で詰める（`slots_inplace`）。
   各blockは自分の候補タイルをshared memoryへ読み、ticket順に「読み終わり」を受け渡してから書くので、
   まだ読んでいないslotを上書きしない（最初の版は受け渡しが順序どおりでなく、S3の220タイル区間で
   証明書が変わった。順序つきに直して一致を確認し、複数blockを使う試験を`tests/fused.py`に加えた）。
   queueの組は詰めた後にCSRの残りへ置く。条件を満たさない・queueが溢れるときは、slotを解放してから
   count→scan→emitで作る。どの経路でもslotと別のCSRバッファが同時に存在しない。
   さらに、filterの直後に両sideのCSRをfilterを通った候補だけに詰め直し、候補数サイズのCSR（slotサイズの
   バッファ）をcofactorの前に解放する（前のsideのCSRは証明書に必要な範囲だけ残る）。
2. **CSR offsetの32bit化（#15）**: 1候補のhit数の上限 hcap = 64×L+64（Lはnormの32bit limb数。hitは
   normを割る異なる素数冪か、dense素数1個ずつ）について、nc×hcap ≤ UINT32_MAX なら32bitのcountとoffsetを使う。
   32bitのcountは書き込みのたびにhcapと比べ、超えたら64bitで数え直す（checked capacity）。
   それ以外は64bit。`GNFS_RESIEVE_WIDE_CSR=1`で64bitを強制、`GNFS_RESIEVE_HIT_CAP`でhcapを小さくして
   作り直しを起こす（どちらも診断用の環境変数。試験で使う）。
3. **bounded chunk（#15）**: 候補がchunk（`GNFS_CANDIDATE_CHUNK`、既定 2^21）を超えるタイルは行で分割する。
   `--all`は点の約0.61が候補になるため、篩う前に分割する。分割は既存のOOM分割と同じで、候補の順序と
   論理座標を変えない。
4. **dense trialの代わり（#4）**: dense素数（法 < w）の判定を、normの多倍長除算から、篩と同じ格子の
   行合同式に変えた。法pの根（divisor 1）は行yで x ≡ A·y+B (mod p) に当たるので、候補(x,y)を32bitの
   乗算と剰余（Barrett、補正1回）で調べる。A・Bはタイルのentryから`dense_prep`がGPUで作る。
   合同式で扱えない根（divisor > 1）を持つ素数は、その素数だけ1回の除算で調べる。互いに素な点では
   1つの素数の根は高々1つしか当たらないので、各素数は高々1回記録される。

### 完了条件の判定

| # | 条件 | 判定 | 証拠 |
|---|---|---|---|
| 1 | 固定64 slotの廃止 | MET | 16 inline slot＋queue（cc0e8e4から）。`resieve-metrics.json` |
| 2 | slotとCSRの同時保持の廃止、前sideのCSRを必要以上に持たない | MET | CSRはslotバッファ内（in-place）、fallbackはslot解放後。filter直後に詰め直し。1タイルのresieve作業領域のpeak: S3 side 0 2.33 MB（masterの配置なら8.45 MB）、side 1 4.32 MB（9.84 MB）、16K side 0 5.19 MB（18.80 MB）、side 1 9.60 MB（21.96 MB） |
| 3 | 32bit offset（保証できるときだけ）、checked capacity、64bitを強制する試験 | MET | S3/16Kの全タイルで32bit（`csr_wide_tiles` 0）。`tests/fused.py`の csr-wide・hit-cap・hit-cap-count |
| 4 | hit分布・充填率・queue peak・CSR bytes・残余一致・overflowで欠落しない | MET | 下の表。queue容量ちょうど/1組不足の試験、`--audit`試験、全runで証明書一致 |
| 5 | `--all`とauditがbounded chunkでメモリ内に完了（S3全1760タイルと16K） | `--all`はMET、`--audit`/`--exact-audit`の全領域はNOT MET | `--all`: S3 1760タイル 499秒、requested 2.04 GB・reserved 3.17 GB・RSS 175 MB。16K 440タイル 590秒、2.05 GB・3.15 GB・198 MB。chunkなし（cc0e8e4）は2タイルで8.11 GB・14.23 GB。auditは下記 |
| 6 | 重複走査の削減 | MET | side 0のroot walk 0（bucketのrecordを1候補あたりS3 4.74、16K 3.75個走査） |
| 7 | dense trialのコスト削減（代案を実装しA/B） | MET | 行合同式: dense kernel時間 13.75→8.65 ms/100タイル（nsys、S3、A・Bをhostで作る中間版c3。最終版はGPUで作る）。wall（同じバイナリで交互3回）S3 6.880→6.370秒、16K 5.292→5.160秒。(a,b)合同式は13.06 msで採用せず |
| 8 | 候補ごとのroot walk・trial prime・fallback・重複率・残余一致（S3/16K、両side） | MET | 下の表（`resieve-metrics.json`の`per_tile`） |
| 9 | prime power・projective・special-qを含むexact auditでの比較 | MET（小領域） | `//:advanced_gpu`（--exact-audit）、`//:fused_gpu`（--audit、dense 3方式・chunk・in-place・32/64bit）。大領域は5のとおり |
| 10 | queue、dedup、FBのreciprocal、sparse hitの再利用 | MET（実装または数値つきで不採用） | queue・sparse hit再利用（side 0）は実装。side 1の再利用はVRAM約2倍で不採用。dedupとreciprocalは下記の測定で不採用 |

**5のaudit**: `--audit`はタイルごとにCPUの参照篩（`cpu_wide`）を全点で行う。S3の1タイルで175秒
（2タイル351秒、GPUのbackendは0.2秒。requested 0.16 GB、RSS 0.88 GB。cc0e8e4で測定）なので、
1760タイルでは約86時間、16Kは1タイルの点が4倍。`--exact-audit`は全点を6M以下の全素数（約41万個）で
試し割りするので、1タイル（3,355万点×2 side）で約2.8×10^13回の多倍長剰余となり、さらに桁違いに重い。
どちらもこの環境と時間で全領域を走らせることはできない。メモリは1タイル（1 chunk）単位で決まり、
タイル数では増えない（auditはタイルを1つずつ処理する）。auditの正しさは試験（小領域、prime power・
projective・special-q・chunk・in-place・32/64bitを含む）で確認した。最終バイナリ（7d502d7）でもS3の1タイルを
`--audit`で通し（175.9秒、requested 0.163 GB、reserved 0.238 GB、RSS 0.855 GB）、CPUの参照と一致し、
shardはcc0e8e4のaudit結果と同じだった。

**10のreciprocalとdedup**: stripで素数ごとに64bit除算を2回にした変種（`executed/diag4-strip-double-division.diff`）でも、
`wide_strip_csr`はnsysで15.24→13.36 ms/100タイル（差は測定のばらつきの範囲）で、除算は律速していない。
FBやCSRに逆数を持たせると根あたり8 B増えるため採用しない。dedupは、重複hitがside 0で0.10〜0.15%、
side 1で0.14〜0.21%なので、除ける仕事はstrip（約15 ms/100タイル）の0.2%程度、約0.03 ms/100タイル。
並べ替えの方が高いため採用しない。指数はhostもGPUも全部除く。

### 候補ごとの指標（GNFS_PROFILE、S3 220タイル / 16K 56タイル、7d502d7）

| 指標 | S3 side 0 | S3 side 1 | 16K side 0 | 16K side 1 |
|---|---|---|---|---|
| hit数（平均/p95/max） | 4.47 / 7 / 13 | 10.43 / 13 / 22 | 4.47 / 7 / 13 | 10.38 / 13 / 21 |
| dense素数のhit | 2.84 / 5 / 12 | 7.14 / 10 / 18 | 3.02 / 6 / 12 | 7.43 / 11 / 17 |
| sparse rootのhit（walkまたはbucketで当たった数） | 1.63 / 3 / 9 | 3.29 / 5 / 14 | 1.45 / 3 / 9 | 2.95 / 4 / 12 |
| walkしたsparse root数/候補（タイル平均/p95/max） | 0 | 115.6 / 295.4 / 419.1 | 0 | 14.7 / 38.1 / 41.9 |
| walkが数えた格子点/候補 | 0 | 5,252 / 13,412 / 19,027 | 0 | 2,296 / 5,941 / 6,531 |
| bucket record/候補 | 4.74 / 5.63 / 6.15 | 0 | 3.75 / 4.46 / 4.55 | 0 |
| denseの判定数/候補（全候補で同じ） | 根1,028（master: 素数1,028） | 根1,123＋除算1（master: 素数673） | 根1,900（1,900） | 根2,038＋1（1,227） |
| resieve fallback | 0 | 0 | 0 | 0 |
| 重複hitの率 | 0.145% | 0.208% | 0.101% | 0.139% |
| slot充填率（16） | 28.0% | 65.2% | 27.9% | 64.9% |
| queue peak/タイル | 0 | 10 | 0 | 22 |
| CSR bytes/タイル（32bit offset） | 159 KB | 333 KB | 868 KB | 1.81 MB |

root walkはタイル全体で1回行うので、候補あたりの値はタイルごとの比（walkしたroot数÷候補数）で、
その分布をタイルについて示した。denseの判定数は「行合同式の根の数＋除算する素数の数」で、
masterの試し割りは素数の数（各素数でnormを多倍長除算）。残余はhostが公開する全証明書で照合する。

### 速度（同じセッションでmasterと交互に各3回、`ab-summary.json`）

| 領域 | 指標 | master 中央値 [min,max] | 7d502d7 中央値 [min,max] | 比 |
|---|---|---:|---:|---:|
| S3 | native wall 秒 | 7.466 [7.441, 7.987] | 6.922 [6.665, 7.327] | 0.927 |
| | process wall 秒 | 8.642 [8.563, 9.078] | 8.021 [7.904, 8.433] | 0.928 |
| | 一意relation/秒 | 8,593 | 9,268 | 1.079 |
| | requested / reserved peak | 0.912 / 1.341 GB | 0.829 / 1.353 GB | |
| 16K | native wall 秒 | 6.346 [6.339, 6.400] | 5.341 [5.338, 5.957] | 0.842 |
| | process wall 秒 | 7.478 [7.475, 7.521] | 6.551 [6.492, 7.119] | 0.876 |
| | 一意relation/秒 | 14,100 | 16,754 | 1.188 |
| | requested / reserved peak | 2.524 / 4.627 GB | 2.805 / 4.650 GB | |

全12 runで関係集合と証明書が一致（S3 b7f0b222…、16K f7c29295…）。このセッションはmasterも以前より遅く
（S3 7.47秒、前回7.09秒）、ばらつきも大きい。比は同じセッションの中だけで比べる。
`--all`のchunkの等価性: chunkした最初の2タイルのshardは、chunkなし（cc0e8e4）の結果と一致した。

dense判定の交互A/B（7d502d7、`GNFS_RESIEVE_COORD=0`（試し割り）と既定の行合同式、各3回、`dense-ab.json`）:
S3 native 6.880 [6.408, 7.225] → 6.370 [6.307, 6.687]秒、16K 5.292 [5.268, 5.311] → 5.160 [5.075, 5.168]秒。
最初の版（A・Bをhostで計算）はS3で試し割りより2%遅かった（hostのmake_entryが1タイル数千回）。GPUで作る形に直した。

### 未計測・限界（追補）

- ncuは使えるようになったが、この追補の時点ではGPU予算の都合で実行していない（追補2で測定した）。
- `--audit`/`--exact-audit`の全領域は上記のとおり実行不能。`--exact-audit`は大きいタイルでは1枚も実行していない（演算量の見積もりのみ）。
- 分割のしきい値（2^21候補）と`--all`の事前分割（点の0.61が候補）は、メモリの上限を決めるための値で、
  他の領域での速度は測っていない。
- GPU時間: 追補の分は3,533秒（約58.9分、中断で無効になったS3 `--all`の230秒と、CPUが主のauditのwallを含む）。合計は`gpu-time.csv`の5,259秒。

## 順0: masterでの再測定（5bの後の時間配分）

順5bと同じ手順（nsys、shard再開で100タイル、定常の80タイル窓）。kernel時間の合計に対する割合
（並行分は重なる）。GPUの空きは窓の壁時計に対する割合。

| 領域（窓） | sieve | resieve | cofactor | setup | GPUの空き |
|---|---:|---:|---:|---:|---:|
| S3（tile 800〜899） | 54.0% | **32.0%**（221.9 ms/100タイル） | 11.3% | 2.0% | 5.0% |
| 16K（tile 200〜299） | 59.0% | **34.5%**（764.9 ms/100タイル） | 5.7% | 0.7% | 3.2% |

resieveの内訳（S3、kernel時間の割合）: walk_fk 16.1%、walk 8.6%、wide_strip_csr 2.7%、trial_hits 2.2%、
wide_pack 1.1%、slots_csr 0.3%。16Kはwalk_fk 18.1%、walk 9.1%、trial_hits 3.8%、strip 1.5%。
resieveは15%を大きく超えるため、実装に進んだ。VRAMはS3でreserved peak 1.34GB/24GBで、制約にはなっていない。
同期プロファイル（GNFS_PROFILE、S3の220タイル）では1タイルの候補が平均7,278、
1候補あたりのhitはside 0で4.47、side 1で10.43。resieve fallbackは0回だった。

## 結論

| 領域 | 指標 | base 中央値 [min,max] | final 中央値 [min,max] | final/base |
|---|---|---:|---:|---:|
| S3（8192×4096、1760タイル） | native wall 秒 | 7.091 [7.058, 7.351] | 6.286 [6.229, 6.441] | 0.886 |
| | process wall 秒 | 8.263 [8.251, 8.592] | 7.401 [7.387, 7.682] | 0.896 |
| | 一意relation/秒（native） | 9,047 [8,727, 9,090] | 10,206 [9,960, 10,300] | 1.128 |
| | requested peak | 0.716 GB [0.715, 0.725] | 0.746 GB [0.632, 0.746] | 1.041 |
| | reserved peak | 1.341 GB | 1.355 GB | 1.011 |
| 16K（16384×8192、440タイル） | native wall 秒 | 6.433 [6.414, 6.493] | 5.217 [5.187, 5.546] | 0.811 |
| | process wall 秒 | 7.652 [7.636, 7.660] | 6.462 [6.328, 6.896] | 0.845 |
| | 一意relation/秒（native） | 13,910 [13,780, 13,950] | 17,150 [16,130, 17,250] | 1.233 |
| | requested peak | 2.524 GB | 2.522 GB | 0.999 |
| | reserved peak | 4.627 GB | 4.655 GB | 1.006 |

各セルn=3、順番はbase/final、final/base、base/finalの交互（`ab-runs-cc0e8e4.csv`、`ab-summary-cc0e8e4.json`）。
このセッションのbaseは順5bの記録より遅い（16Kで6.10→6.43秒）。比較は同じセッション内のbaseとfinalの間だけで行う。

- **等価性**: 12 runすべてで関係集合（数値順canonical (a,b)のSHA-256）と全タイル証明書hashが幅ごとに一致し、
  順5入口・5bの参照と同じ（S3: 一意64,153、証明書 b7f0b222…。16K: 一意89,485、証明書 f7c29295…）。
  GNFS_PROFILEの短い区間（S3 220タイル、16K 56タイル）でも、marked・hits0・hits1・filtered・cof_bothの数と
  証明書がbaseと一致（`experiments.csv`）。nsysの4区間も参照shardと一致（不一致0）。
- ホストは公開する全証明書でGPU残余とCPUの再計算を照合する（不一致なら例外）。auditのテストは下記。
- 128bit fixture（`validation/step4/wide128.poly`、`--all`）は期待どおり
  `2,1:8000000b,80000407,800007d1,4000e58bb:25` を回収した。
- nsys（finalの同じ窓）: resieveのkernel時間はS3で221.9→122.1 ms/100タイル（−45%、割合21.7%）、
  16Kで764.9→367.5 ms（−52%、割合20.6%）。S3はGPUの仕事が減ったため空きが5.0%→10.1%に増えた。
- requested/reserved peakはアロケータの値（CUDA context等を含むプロセスVRAMではない）。S3のrequested peakは
  run間で0.63〜0.75GBと揺れる（stream間のタイミング）。reservedの増加は1%前後。

## 変更内容

1. **side 0のresieveをbucketから作る（#4「sieveのhitの再利用」）**: fused sieveのside 0はside 1の生存点（gate）
   だけをbucketに書く。最終候補はgateの部分集合なので、bucket_walkがside 0のrecordと同じ位置に素数も書き
   （spillしたrecordにも）、resieveはこれを走査して候補のbitを確かめるだけにした（`bucket_hits`）。
   side 0のroot walk（walk/walk_fk）は無くなった。走査するrecordは1候補あたりS3で4.23、16Kで3.60。
   fused経路が使われないタイル（`--all`、幅4096未満、fused fallback）は従来のwalkのまま。
2. **side 0のbucket枠を1/8から1/32へ**: side 0のbucketは素数の配列と一緒にresieveまで生きるようになったため。
   1タイルで一番埋まったside 0 bucketは、新しい枠の平均11%（S3）・17%（16K）。満杯でもspillで正確に処理する。
   1/8のままだと、同じ大きさのブロックがstreamごとに1つ増え、reserved peakがS3で+8.6%、16Kで+9.3%増えた
   （中間版new3の交互A/B）。1/32でreservedはbaseとほぼ同じに戻った。
3. **固定64 slotを廃止（#15）**: 1候補あたりinline slot 16個と、溢れた(候補, 素数)の上限付きqueue
   （容量はmax(候補数, 1024)組）。1回の走査で数と内容を出し、溢れた組だけをqueueからCSRの残りへ置く。
   side全体の再実行は、queueが溢れたときだけ（count→scan→emitで正確に作り直す）。
   slotの領域は1候補あたり256 bytes → 72 bytes（slot 64 + queue 8）、72%減。C=100万なら244.1 MiB → 68.7 MiB。
   総数とqueue数は1回のD2Hでまとめて読む（1 sideあたりの同期は2回から1回）。
4. **粗い候補map**: 256点に1 bitの候補map（S3で16 KB、16Kで64 KB。ほぼL1に載る）で、ほとんどのhitを
   bitmap（L2）を読む前に捨てる。候補は全点の約2e-4。S3のpipelineでは差が出ず、16Kで約5%速い（下記）。

診断用の環境変数（CLIは増やしていない）: `GNFS_RESIEVE_SLOTS`（0でcount→scan→emit）、
`GNFS_RESIEVE_QUEUE_CAP`、`GNFS_RESIEVE_BUCKETS=0`（side 0もwalk）。

## 各変更の切り分け（GNFS_PROFILE、1タイルずつ同期、S3の220タイル、`experiments.csv`）

resieveのkernel合計秒（walk、walk_fk、trial_hits、strip、slots/queue、bucket_hits、coarse_bits、pack）。

| 版 | resieve 秒 | walk_fk | walk | 備考 |
|---|---:|---:|---:|---|
| base | 0.378 | 0.213 | 0.103 | 64 slot |
| capture＋slot 16（new3） | 0.250 | 0.123 | 0.054 | side 0のwalkが無くなる |
| 同、side 0もwalk（`GNFS_RESIEVE_BUCKETS=0`） | 0.392 | 0.216 | 0.105 | slot 16だけでは速くならない |
| final（粗いmapあり） | 0.224 | 0.104 | 0.037 | coarse_bitsを含む |
| 16K 56タイル: base → final | 0.287 → 0.150 | 0.130 → 0.062 | 0.101 → 0.026 | |

pipelineの交互A/B（各3回、`ab-steps.json`）:
- base→new3（capture＋slot 16、side 0は1/8）: S3 native 0.900、16K 0.899。reservedは+8.6%/+9.3%。
- new4（1/32）→new5（＝final、粗いmap）: S3は6.399 [6.363, 6.493] → 6.392 [6.240, 6.443]秒で差なし。
  16Kは2組計6回ずつでnew4中央値5.53秒、new5 5.25秒（2組目は範囲も重ならない: [5.457, 5.578] vs [5.231, 5.396]）。

## 否定的な結果・採用しなかったもの

- **resieveのwalk_fkを1 entry 1 threadに（5bのbucket_walkと同じ形）**: 0.2158秒（base 0.2126秒）で効果なし。元に戻した。
- **count→scan→emit（slotなし）**: side 1のwalkを2回行うため0.439秒（slot 16の0.249秒より76%遅い）。
- **slot 8・4**: queue容量max(候補数,1024)では全タイルでqueueが溢れ、作り直しで0.62秒。
  queueを大きくすればslot 16とメモリが変わらない。slot 64は0.253秒で16と同じ。
- **resieveをすべてFKに（境界=w）**: walk_fkが0.443秒になり大幅に遅い（小さい法はthreadが少なく偏る）。
- **side 1もbucketから作る**: resieveは0.248→0.103秒だが、bucket_walkが+0.078秒（素数を書く分）。
  1回ずつのpipelineでS3 6.29秒・16K 5.51秒（new3/new4と同程度）、requested peak 1.66GB/5.47GB、
  reserved 2.27GB/8.29GB（S3/16K）。メモリが倍近くになるため不採用。
- **同じ素数のdedup**: 重複hitの率はside 0で0.10〜0.15%、side 1で0.14〜0.21%。stripの1回の剰余に対して
  並べ替えの方が高いので実装していない（指数はhostもGPUも全部除いている）。
- **reciprocalの事前計算（strip）**: stripはkernel時間の2.5%（S3）で、未実施。
- 診断: candidate bitmapを読まない変種（結果は正しくない）でwalk_fk 0.122→0.082秒。粗いmapで0.104秒まで来た。

## #15・#4の指標（GNFS_PROFILE、final、`resieve-metrics.json`）

| 指標 | S3（220タイル） | 16K（56タイル） |
|---|---|---|
| 1候補のhit数 side 0（平均/p95/max） | 4.47 / 7 / 13 | 4.47 / 7 / 13 |
| 1候補のhit数 side 1（平均/p95/max） | 10.43 / 13 / 22 | 10.38 / 13 / 21 |
| slotの充填率（16 slot）side 0 / side 1 | 28.0% / 65.2% | 27.9% / 64.9% |
| queueに入った組（合計）/ 1タイルのpeak（side 1） | 652 / 10 | 553 / 22 |
| queueの容量（1タイル） | max(候補数,1024)＝約7,278組 | 約39,721組 |
| CSR bytes / タイル（offset 8B×(C+1)＋素数4B×hit）side 0 / side 1 | 188 KB / 362 KB | 1.03 MB / 1.97 MB |
| resieve fallback（作り直し） | 0 | 0 |
| 重複hitの率 side 0 / side 1 | 0.145% / 0.208% | 0.101% / 0.139% |
| side 0のroot walk | 0（record 4.23個/候補を走査） | 0（3.60個/候補） |
| side 1のroot walk | 変更なし（全sparse entryを1回） | 同左 |

baseの値は、hit数・重複・fallbackが同じ（候補とhitの集合が同一のため）。slot領域だけが256 B/候補だった。

## 受入条件との対応（cc0e8e4時点の判定。上の追補で更新）

- **#15**: hit数分布、slot充填率、queue peak、CSR bytes、GPU/CPU残余一致、overflowで欠落しないこと
  （queue容量をpeakちょうどにすると作り直しなし、1組少ないと作り直しで同じ結果。`tests/fused.py`）は満たす。
  **未達**: `--all`とauditの「bounded chunkでメモリ制限内に完了」は、slot領域が72%減ったことと既存のOOM分割に
  頼っており、大きな`--all`領域では確かめていない（テストは小さい領域）。CSR offsetの32bit化は行っていない。
  slotとCSRの同時保持は残る（slotが小さくなっただけ）。このためCloseの条件は全部は満たしていない。
- **#4**: fallback頻度（0）、重複率、残余一致、prime power・projectiveを含むaudit（`//:advanced_gpu`、
  `//:fused_gpu`、--audit/--exact-audit）は満たす。side 0のsieve hitの再利用、overflow候補だけの再処理は実施。
  **未達**: dense trial（trial_hits、kernel時間の2〜4%）の削減、reciprocal、dedupは未実施。
  root walk数とtrial prime数は、候補あたりの正確な数としては数えていない（side 0がwalk 0になったこと、
  trial listは変更なし、だけを示す）。
- 次の候補（提案）: resieveは20%前後まで下がり、S3ではGPUの空きが10%に増えた。sieve（bucket_walk 38〜40%、
  row_pre_mark 22〜30%）が再び最大で、5bで未解決のFK群のatomicとrow_pre_markが次の対象。
  S3では空きが#25のゲート10%付近に来たため、#3/#25の再評価も候補。

## テスト

CPU CIの全項目（`.github/workflows/cpu.yml`の16件と`//:nvrtc_smoke`、`//:gnfs`のビルド）と、
GPUの`//:advanced_gpu`・`//:gpu_e2e`・`//:fused_gpu`はすべて成功。`//:fused_gpu`には、side 0もwalkする版、
count→scan→emit、slot 1（ほぼ全hitがqueue）、queue容量ちょうど/1組不足（作り直し）、side 0のspillしたrecordの
素数の各変種を追加し、--auditでCPU参照と比較する。queue境界のロジックはGPUの中だけにあるため、CPU CIでは
kernelのコンパイル（nvrtc_smoke）だけを確かめる。

## 測れなかったもの・限界

- ncu（DRAM bytes、achieved occupancy、warp stall）は権限がなく未計測（ERR_NVGPUCTRPERM、設定は変更していない）。
- 指標の分布はGNFS_PROFILEの短い区間（S3 220、16K 56タイル）。pipeline中のfallback回数は数えていない（profileの数え上げだけ）。
- 速度の数値はこの1台・このdriver・この領域のもの。fused無効の幅（2048など）や他の多項式は測っていない。
  side 0の枠1/32はRSA-129の2領域で決めた。gateを通る点が多い入力ではspillが増え得る（結果は正確）。
- 作業中に所有者の都合で中断があり、実行中だったGPUテスト（`gpu-time.csv`のtest-gpu-all、rc=3）は無効とし、
  全部やり直した（test-gpu-all-rerun）。ベンチマークは中断時に動いていなかった。
- GPU時間: `gpu-time.csv`の合計1,723秒（約28.7分。中断したテストの216秒、NVRTC compile、テスト、nsysを含む）。

## 再現

```bash
bazel build //:gnfs_native && executed/stage.sh final      # out/step5c/<dir> にexeをコピー
executed/ab.sh s3 final-s3 base final; executed/ab.sh k16 final-k16 base final
py -I validation/step5c/summarize_ab.py ab-summary.json ab-runs.csv out/step5c/abf/s3 out/step5c/abf/k16
executed/run1.sh out/step5c/exp/NAME out/step5c/final s3short 0 GNFS_PROFILE=1   # 同期プロファイル
py -I validation/step5c/export_experiments.py validation/step5c out/step5c/exp
executed/seg.sh s3 final-s3-0800 final 800 100 6 && py -I validation/step5-entry/analyze_nsys.py out/step5c/nsys/final-s3-0800.sqlite --depth 6
```

`seg.sh`は`out/step5c/ref/<region>`（baseの全タイルrun）を参照shardに使う。

| ファイル | 内容 |
|---|---|
| ab-runs.csv / ab-summary.json | master対7d502d7の交互A/B（S3・16K、追補） |
| ab-runs-cc0e8e4.csv / ab-summary-cc0e8e4.json | master対cc0e8e4の交互A/B |
| ab-summary-c5.json、dense-ab.json | 中間版c5のA/B、dense判定（試し割り対行合同式）のA/B |
| large-runs.json | `--all`のS3全1760タイル・16K全440タイル、chunkなしの2タイル、`--audit`の2タイル |
| nsys-dense-strip.json | dense判定とstripの除算のnsys集計 |
| ab-steps.json | 途中段階のA/B（base→new3、new4→new5）と単発のpipeline run |
| experiments.csv / experiments.json | GNFS_PROFILEの実験（変種・slot数・診断） |
| resieve-metrics.json | #15/#4の指標（hit分布、充填率、queue、CSR bytes、重複率、fallback） |
| nsys-*.json | nsysの集計（base/final × S3/16K） |
| executed/ | 実際に使ったスクリプトと診断変種のdiff |
| ab-runs-r4.csv / ab-summary-r4.json / ab-significance-r4.json | 追補2: master対最終の交互A/B（各7回）と並べ替え検定 |
| dense-ab-r4-summary.json / dense-ab-r4-runs.csv | 追補2: 同じバイナリの試し割り対行合同式（CSVのbaseが試し割り、rowが行合同式） |
| nsys-dense-r4.json、nsys-r4/ | 追補2: 100タイル窓のdense・strip kernel時間（master、最終、試作） |
| ncu-summary-r4.json、ncu-r4/ | 追補2: ncuのDRAM bytes・stall・occupancy（`executed/ncu2.sh`） |
| resieve-metrics-7b032bf.json、experiments-7b032bf.csv | 追補2: 最終コードの候補ごとの指標 |
| exact-audit-s3-tile0-box600.json、exact-audit-s3-h8-rate.json、audit-k16.json | 追補2: S3タイルのexact audit（600秒の枠）、8行の完走（速度）、16K 1タイルの`--audit` |
| executed/proto-tree-walk-recip.diff | 追補2: 試作（COORD=3 walk、4 remainder tree、STRIP_RECIP=1）。7b032bfに当て、`tools/generate_device.py`を再実行する |
| executed/nsysall.sh、abn.sh、abenvn.sh、ncu2.sh、exact_audit.py、wide128.sh、cert.py、ksum2.py、ncusum.py、significance.py | 追補2の測定・集計スクリプト |
| gpu-time.csv、manifest.json | GPU時間、来歴 |
