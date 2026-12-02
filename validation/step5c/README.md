# 順5c: resieveの固定slot廃止と重複走査の削減（#15・#4、2026-12-02 JST）

RTX 4090 / WDDM / driver 617.42、NVRTC 13.0.2、Bazel。比較は同じセッション内で
base（origin/master `f645603` の `//:gnfs_native`、SHA-256 5ec7ec5d…。順5bのnewと同じ）と
final（commit cc0e8e4、SHA-256 ebd3a9eb…）を交互に実行した。warm CUBIN cache、CUDA driver disk cache無効、
event計測off、GNFS_PROFILE無効、inflight 6（既定）。背景アプリは停止していない。
TDR・電力上限・clockは変更していない。来歴は `manifest.json`。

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

各セルn=3、順番はbase/final、final/base、base/finalの交互（`ab-runs.csv`、`ab-summary.json`）。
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

## 受入条件との対応（厳しめに判定）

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
| ab-runs.csv / ab-summary.json | master対finalの交互A/B（S3・16K） |
| ab-steps.json | 途中段階のA/B（base→new3、new4→new5）と単発のpipeline run |
| experiments.csv / experiments.json | GNFS_PROFILEの実験（変種・slot数・診断） |
| resieve-metrics.json | #15/#4の指標（hit分布、充填率、queue、CSR bytes、重複率、fallback） |
| nsys-*.json | nsysの集計（base/final × S3/16K） |
| executed/ | 実際に使ったスクリプトと診断変種のdiff |
| gpu-time.csv、manifest.json | GPU時間、来歴 |
