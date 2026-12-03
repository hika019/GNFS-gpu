# 順5b: fused sieveの局所化と16K幅のfused（#14・#1、2026-12-02 JST）

RTX 4090 / WDDM / driver 617.42、NVRTC 13.0.2、Bazel。比較は同じセッション内で
base（origin/master `d8cedb5` の `//:gnfs_native`、SHA-256 3c292b89…。順4・順5入口と同じ）と
new（commit 54cfb41、SHA-256 5ec7ec5d…）を交互に実行した。warm CUBIN cache、CUDA driver disk cache無効、
event計測off、GNFS_PROFILE無効、inflight 6（既定）。背景アプリは停止していない。
TDR・電力上限・clockは変更していない。来歴は `manifest.json`。

## 結論

| 領域 | 指標 | base 中央値 [min,max] | new 中央値 [min,max] | new/base |
|---|---|---:|---:|---:|
| S3（8192×4096、q-tiles 8、1760タイル） | native wall 秒 | 11.785 [11.694, 12.164] | 7.112 [7.037, 7.200] | 0.604 |
| | process wall 秒 | 12.991 [12.759, 13.329] | 8.217 [8.196, 8.322] | 0.633 |
| | 一意relation/秒（native） | 5,444 [5,274, 5,486] | 9,020 [8,910, 9,116] | 1.657 |
| | requested peak | 1.235 GB [1.067, 1.325] | 0.830 GB [0.798, 0.912] | 0.672 |
| | reserved peak | 2.348 GB | 1.341 GB | 0.571 |
| 16K（16384×8192、q-tiles 2、440タイル） | native wall 秒 | 20.139 [20.125, 20.162] | 6.100 [6.100, 6.112] | 0.303 |
| | process wall 秒 | 21.240 [21.222, 21.271] | 7.220 [7.192, 7.308] | 0.340 |
| | 一意relation/秒（native） | 4,443 [4,438, 4,446] | 14,670 [14,640, 14,670] | 3.302 |
| | requested peak | 6.917 GB | 2.805 GB [2.524, 2.805] | 0.406 |
| | reserved peak | 7.446 GB | 4.627 GB | 0.621 |

各セルn=3。順番はbase/new、new/base、base/newの交互（`ab-runs.csv`）。
同じq範囲（1,000,000〜1,003,000、220 special-q）を両方の幅で使った。S3と16Kは別の探索領域なので、
幅の間の数値を比べて高速化とはしない。比較は同じ幅のbaseとnewの間だけ。

- **等価性**: 12 runすべてで、関係集合（数値順canonical (a,b)のSHA-256）と全タイル証明書hash
  （`tools/timing_study.py`と同じ方法）が幅ごとに一致。S3は順5入口の参照と同じ
  （一意64,153、unique 6e739e24…、証明書 b7f0b222…）。16Kは一意89,485、証明書 f7c29295…。
  GNFS_PROFILEの短い区間（S3 220タイル、16K 56タイル）でも、marked数と証明書がbaseと一致。
- 128bit fixture（`validation/step4/wide128.poly`、`--all`）は期待どおり
  `2,1:8000000b,80000407,800007d1,4000e58bb:25` を回収した（この経路はfusedを使わない）。
- 16Kはbaseでは非fused経路（32bitスコア2本、1タイル1 GiB）だった。newは8192列の区間に分けて
  fusedで処理する。S3の改善は、主にbucket_walkの行カウンタatomicの集中を解消したことと、
  FK境界（fk_min）の再調整による（下の内訳）。
- requested/reserved peakはアロケータの値（CUDA context等を含むプロセスVRAMではない）。

## 変更内容

1. **bucket_walkの行カウンタ**: 1 warpは同じ64行chunkの連続32 entryを持ち、隣のwarpは別のchunkを持つ
   （以前は連続threadがすべて同じchunkで、常駐する全threadが同じ数行のカウンタに集中していた）。
   warp内で同じbucketに当たったlaneは `__match_any_sync` でまとめ、1回のatomicで枠を確保する。
2. **FK群**: 以前は entry×64chunk のthreadを起動し、FK基底を持つentryは63/64のthreadが何もせず終了していた。
   entryごとに1 threadにし、FK基底のないentry（S3でside 1が約27個/タイル、side 0が約4個/タイル）はrare listへ入れ、
   別のlaunchで64行chunkごとに処理する。rare listの上限は256で、超えたら従来どおり全体を旧経路で再計算する。
3. **bucketのspill（#14の「overflow行のみ救済」）**: (行, 区間)のbucketが満杯なら、
   (key, record)を1 sideにつき上限付きのpool（既定 8×w組）へ入れる。row_pre_markは満杯のbucketだけpoolを走査する。
   旧経路（タイル全体の再計算）へ戻るのは、pool・rare list・候補listが溢れたときだけ。
   S3の220タイル区間では、baseで5タイル（2.3%）あった全面fallbackが0になった。
   5タイルとも、FK基底のない疎なentryが1行全部に当たり（w個のhit）、その行のbucketが溢れていた。
4. **16K幅（#1）**: 1行のスコアが48 KiBを超えるとき、行を8192列（32 KiB）の区間に分け、1 blockで1区間を処理する。
   bucketのkeyは y×区間数＋(x>>13)。論理タイルのw・h、位置、候補ID、seed、special-qのbiasは変えていない。
   48 KiB以下の幅（S3）は区間1つで、従来と同じ形。
5. **fk_min**: fused有効時のFK境界を w×128 から w×32 に変更（S3で262,144、16Kで524,288）。
   resieveも同じ境界を使うため、resieveのkernel時間も変わる（下記）。
6. **同期**: 1 sideにつきD2Hの同期を2回から1回に減らした（overflowと件数を1つの配列で読む）。

32bitスコアのまま。16bitスコアは、#14の飽和の証明を行っていないため導入していない。

## 原因の切り分け（GNFS_PROFILE、1タイルずつ同期、S3の220タイル）

ncuはカウンタ権限がない（ERR_NVGPUCTRPERM、変更していない）。そのため、kernelの一部を外した
診断用の変種（結果は正しくない。速度の内訳を見るだけ）で比べた。変種のコードは
`executed/exp-bucket-walk-variants.diff`（コミットしていない）。値はkernel合計秒（`experiments.csv`）。

| 変種（side 1の疎なentry） | bucket_walk 秒 |
|---|---:|
| base | 0.654 |
| warp内でatomicをまとめる | 0.424 |
| chunkをwarpごとに分散 | 0.304 |
| 両方 | 0.284 |
| 診断: atomicもstoreもなし（walkだけ） | 0.145 |
| 診断: atomicだけ（storeなし） | 0.563 |

atomicだけで0.563秒かかり、walkだけなら0.145秒なので、**行カウンタへのatomicの集中が主因**。
散らばったstoreの寄与は約0.09秒。group別（exp2）では、side 1の行walk群が0.50→0.13秒、
side 1のFK群は0.15→0.12秒（threadを1/64にした効果）。side 1のFK群はwalkだけなら0.031秒なので、
FK群のatomicは**まだ支配的で未解決**（hitの行がランダムで、warp内でまとめられない）。
side 0はgateで書き込みが少なく、walkそのものが時間を決めている（0.09＋0.055秒）。

DRAM帯域は計測していない。「メモリ帯域で律速」は確認していない。

### 区間の幅、64 KiB opt-in、thread数（16K、56タイル）

| 構成 | row_pre_mark 秒 |
|---|---:|
| 8192列×2区間、512 threads（採用） | 0.275 |
| 4096列×4区間、512 threads | 0.400 |
| 16384列×1区間（64 KiB dynamic shared opt-in）、512 threads | 0.337 |
| 16384列×1区間（opt-in）、1024 threads | 0.260 |
| 8192列×2区間、1024 threads | 0.331 |

opt-in＋1024 threadsはrow_pre_markで約5%速いが、wall全体の差は測定のばらつきの範囲。
区間方式は、driverの属性設定が不要で、どの幅でも動く（32K幅の行は128 KiBで、4090のopt-in上限99 KiBを超える）。
このため区間方式を採用し、opt-inの試作は戻した。S3（8192幅）は512 threadsが最良（256: 0.265、1024: 0.299、512: 0.249秒）。

### fk_min

GNFS_PROFILEで、bucket_walk＋resieveのwalk/walk_fkの合計秒（S3 220タイル）:
64K 0.801、128K 0.766、256K 0.766、512K 0.787、1M（旧既定）0.842、2M 1.06。
16Kでは2M（旧既定）0.607、512K 0.533。

パイプライン（計測off、inflight 6、S3 1760タイル、交互3回ずつ、`fk-min-ab.csv`）:

| 比較 | native wall 中央値 [min,max] 秒 |
|---|---:|
| w×32（新既定） | 7.001 [6.980, 7.008] |
| w×128（旧既定） | 8.409 [8.401, 8.516] |
| w×32（別の3回） | 7.022 [6.970, 7.047] |
| w×16 | 6.854 [6.832, 7.225] |

w×16は範囲が重なるので採用しない。全runで関係集合が一致。

### bucketの使用率（GNFS_PROFILE、new）

| 領域 | side 1の使用率（格納/枠） | 溢れたkey | spillしたrecord | rare entry/タイル | side 0の使用率 |
|---|---:|---:|---:|---:|---:|
| S3 220タイル | 76.6% | 5 | 33,893 | side1 26.7、side0 4.2 | 0.8% |
| 16K 56タイル | 76.0% | 0 | 0 | side1 22.7、side0 3.6 | 1.0% |

side 1の枠は平均の約1.3倍（1.25×平均＋256）。side 0の枠は大きすぎるが、side 1のbufferを解放した後に確保するので、
peakには影響しない。

## nsysでの再測定（順5入口と同じ手順、S3 tile 800〜899、inflight 6）

| | base（順5入口） | new |
|---|---:|---:|
| GPU稼働 | 90.8% | 92.8% |
| GPU稼働 ms/タイル | 6.10 | 3.76 |
| sieve kernel ms（100タイル） | 584.6 | 365.5 |
| resieve kernel ms | 204.8 | 230.5 |
| cofactor kernel ms | 75.0 | 77.6 |

newの上位kernel: bucket_walk 33.5%、row_pre_mark 18.3%、walk_fk 17.0%、cof_coop 9.3%、walk 8.8%。
resieveの増加（+12.6%）はfk_minの変更でwalk_fkの仕事が増えたため。sieveとresieveの合計は789→596 ms（−24.5%）。
GPUの空きは7.2%（隙間1,405個、中央値4.9µs）。生成shardは参照と一致。トレースのhashは`manifest.json`。

## 受入条件との対応（厳しめに判定）

- #1: 同一領域のexact mark一致（S3/16Kの短い区間でmarked一致）、relation集合と証明書の一致、
  16K幅でのfused化、fallback回数の減少（全面fallback 5→0/220タイル）、定常のrelations/s改善は満たす。
  **DRAM read/write bytesの減少は計測できていない**（ncu不可）。A/B/Cの比較は、A（opt-in）とB（区間）を比較した。
  C（論理16Kを保ったまま内部タイルを細分）は、Bが論理タイルと候補IDを保つので別には作っていない。
- #14: 16K幅で64 KiBのopt-inを調べ、区間方式を選んだ。overflow行だけの救済（spill）、
  peak requested/reservedの比較、bucket使用率・fallback数の比較は実施。
  **未実施**: count＋prefix sum＋packed record（数えるpassはwalk全体をもう一度行う必要があり、
  walkだけで0.145秒/0.284秒という上の測定から、bucket_walkが大きく遅くなると判断）、
  row-band（例: 512行）単位の処理と作業領域の再利用（16Kのside 1のbucketは1タイル約337 MBが残る）、
  非fused fallbackの片側ずつの処理（2本の32bitスコアは、--all等とoverflow時に残る）、16bitスコア。
  root walk数は、bucket_walkのgrid中央値が38,754→1,521 blocks（nsys）。
- spill・区間の境界・rare entry・2種類のoverflow fallbackは、`tests/fused.py`（`//:fused_gpu`、--auditでCPU参照と比較）で
  旧経路と一致することを確認する。区間内のhit数は`tests/unit.cpp`（CPU CI）で総当たりと比較する。

## テスト

CPU CIの全項目（`.github/workflows/cpu.yml`の16件と`//:nvrtc_smoke`、`//:gnfs`のビルド）と、
GPUの`//:advanced_gpu`・`//:gpu_e2e`・`//:fused_gpu`はすべて成功。

## 測れなかったもの・限界

- ncu（achieved occupancy、warp stall、DRAM bytes）は権限がなく未計測。
- `executed/ab.sh`はnvidia-smiを200msで記録したが（`out/step5b/ab/*-smi.csv`、コミットしていない）、電力・使用率はボード全体の値で、ここでは解釈しない。
- 速度の数値はこの1台・このdriver・この領域のもの。他のGPU、他の多項式、2048幅など
  fused無効の幅（fk_minは旧値のまま）は測っていない。
- 16Kのbaseは、同じ探索領域の非fused経路。CLIの幅を変えた比較はしていない。
- GPU時間: `gpu-time.csv`（ビルド後のNVRTC compile、テスト、nsysを含むGPU実行の壁時計の合計）。

## 再現

```bash
bazel build //:gnfs_native && executed/stage.sh new3     # out/step5b/<dir> にexeとmanifestをコピー
executed/ab.sh s3 s3      # base/new3 交互3回（S3）。k16は executed/ab.sh k16 k16
py -I validation/step5b/summarize_ab.py ab-summary.json ab-runs.csv out/step5b/ab/s3 out/step5b/ab/k16
executed/run1.sh out/step5b/exp/NAME out/step5b/new3 s3short 0 GNFS_PROFILE=1   # 同期プロファイル
py -I validation/step5b/export_experiments.py validation/step5b out/step5b/exp
executed/s3seg.sh new3-i6-0800 new3 800 100 6 && py -I validation/step5-entry/analyze_nsys.py out/step5b/nsys/new3-i6-0800.sqlite --depth 6
```

| ファイル | 内容 |
|---|---|
| ab-runs.csv / ab-summary.json | S3・16Kの交互A/B（各run、中央値・範囲、hash、VRAM） |
| experiments.csv / experiments.json | GNFS_PROFILEの実験（変種、区間、thread数、fk_min、bucket統計） |
| fk-min-ab.csv | fk_minのパイプラインA/B |
| nsys-new3-tiles800.json | nsysの集計（`analyze_nsys.py`の出力） |
| executed/ | 実際に使ったスクリプトと診断変種のdiff |
| gpu-time.csv、manifest.json | GPU時間、来歴 |

## #1の受入判定の追補（2026-12-03 JST）

当時のbase/new3のbinary hashを照合し、現在利用可能なNsight ComputeでDRAM read/writeを計測した。
同一16Kタイル3領域でread約89%・write約91〜94%の減少を確認し、全440タイルの交互各3回でも
同じ証明書・一意集合とunique relations/s改善を再確認した。最新masterの実サイズ16K bitmapも非融合参照と全word一致した。
これにより#1の「DRAM未計測」という保留を解消した。完全な条件・生データ・受入判定は
[`validation/issue1/README.md`](../issue1/README.md)を参照。#14全体の完了を意味するものではない。
