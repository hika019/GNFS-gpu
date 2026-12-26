# 非同期カーネル計測と再現ベンチ（#44・#46）

## WDDM dispatch制約

`--gpu-dispatch-profile auto`（既定）はCUDAのkernel execution timeout属性で判定する。
watchdog有効時の`bounded`は、2^25点以下の内部chunk、未解決補因子のCPU引継ぎ、
全launchのevent計測を使う。CPUには元のcofactor設定を渡し、GPUのwork capを棄却条件にしない。
内部chunk数はlogical tileの座標・shard・再開単位を変更しない。

boundedではpending event対が64件に達した場合だけ追加stream同期を行う。
`kernel_timing extra_syncs`にその回数を出す。GNFS_PROFILEの同期計測を指定した場合は
その計測で各launchの経過時間を検査する。event計測時はsample_every=1を必須にする。
観測maxが1000msを超えた場合、後続launchを止めてexit 2にする。
この観測は完了後であり、OS watchdogより先に停止する保証や時間によるpreemptionではない。
CUDA timeout/driver errorはallocation OOMとして再試行せず、同じCUDA contextを再利用しない。
新プロセスから同じコマンドで確定済みrelation shardを再開する。

ECM/BrentのGPU checkpoint分割、FKの極端なroot密度、GPU Krylov/Mksolは未対応。
GPUの長い補因子dispatchはCPUへ逃がす初期実装で、性能とのtrade-offを測定する必要がある。
既定TDR設定・レジストリは変更しない。30分以上の混合負荷と実driver reset後の再開は別途受入検証が必要。

`tools/wddm_stress.py --dispatch-profile bounded`で制約経路を指定できる。
reportは各run/各kernelのp99上界<=250ms、max<=1000msを必須にし、sample欠落も不合格にする。
このp99判定はrun別上界に対する保守的な判定で、pooled p99を再構成した値ではない。
`application_stress_passed`とは別にdriver-events.jsonの照会可否・範囲・reset件数を確認する。

## 使い方（throughputプロファイル）

GPU収集で `GNFS_KERNEL_TIMING=1` を指定するとCUDA event計測を有効にする。
`throughput`では既定は無効。`bounded`では常に全件計測する。`GNFS_KERNEL_SAMPLE_EVERY=16` は、各ストリーム・工程・カーネルの
最初と以降16回ごとを測る。未指定の1は全launchを測る。
同期する従来の `GNFS_PROFILE` とは併用できない。

event対はストリームごとに最大256個を再利用する。開始・終了eventをそのストリームへ
recordし、既存のD2H待ちやストリーム返却時の同期が完了した後だけelapsed timeを読む。
`throughput`では計測のための `cuCtxSynchronize` / `cuStreamSynchronize` / `cuEventSynchronize` は追加しない。
容量不足やキャンセルはdropとして記録する。`kernel_timing` のpendingと
各 `kernel_time` のdroppedが0でない試行を、完全な計測として扱わない。

各 `kernel_time` は工程・カーネル名、launch数・sample数、合計・推定合計、min/max、
p50/p95/p99の上界を出す。分位点はmicrosecond単位のlog histogram（1 octaveに8 bin）の
上界を観測maxで丸めた値。生sampleを全件RAMへ保持しない。
間引き時の `estimated_ms` はsample平均×全launch数で、推定値である。
event間隔は同一ストリームのlaunchを囲むGPU時間で、他ストリームとの競合や
preemptionも影響する。排他的なSM占有時間やTDRの厳密な判定時間ではない。

## 工程と重複時間

| 工程 | 含むもの |
|---|---|
| setup | GPU FB Entry生成 |
| sieve | score、fused norm gate、candidate bitmapとrank |
| resieve | candidate pack、素因子hit生成・CSR、strip、残余filterとpack |
| cofactor | 64/128bit補因子、軽量判定・ECM/Brent、相手側の棄却 |
| certificate | 生存証明書の選別・圧縮 |

CPU側は `verify_seconds`（独立検証）、`commit_seconds`（shard/journal書き込み）、
`queue_wait_seconds`（future待ち）、`host_other_seconds` を記録する。FB生成時間は既存行、
NVRTCはcache hit/miss/disabledとcompile/setup時間を別の行へ出す。

GPU eventの合計は並行ストリームで重なるため、wall時間へ足さない。
`gpu_stage_*_work_share` はGPU event合計を分母とした処理量の内訳で、E2E wall shareではない。
既存の `backend_seconds` もworker経過時間の和であり、初期化待ちが複数workerに重複する。
host時間とqueue待ちもGPUの処理と重なる。これらを単純に足してE2E時間とはしない。

## cold/warmとoff/onの比較

`tools/bench.py` / `//:bench` は `--cache-state cold|warm` と
`--kernel-timing off|on` を受け付ける。coldは実行ごとに新しい空のCUBIN cache、
warmは事前実行したcacheを使い、実際のmiss/hitを検査する。
どちらもCUDA driver disk cacheは無効にする。ここでwarmとは**NVRTC CUBIN cacheの状態**で、
GPU contextやOSのcacheまで温度を管理したという意味ではない。
`GNFS_NVRTC` の直接指定は従来からCUBIN cacheを無効にするため、この比較では使わない。

`//:timing_study` は4条件×3回以上を実行し、各巡でoff/onの先行順を交互にする。
各runのmanifest・log・JSON/CSV、全体の `study.json` / `study.csv` を保存する。
数値順のcanonical(a,b)集合と、時刻付きfooterだけを除いた全tile証明書のhashを比較する。
overheadはon/offの中央値比−1をcold/warmそれぞれに出す。目標はprocess/native wallとも5%以下。
目標を超えたこと自体を性能改善で隠さず、値とばらつきを記録する。

Windowsでの再実行例（新しい出力先を使う）:

```powershell
bazel build //:gnfs_native //:timing_study
New-Item -ItemType Directory out/my-measure
Copy-Item bazel-bin/gnfs_native.exe out/my-measure/gnfs_native.exe
Copy-Item bazel-bin/gnfs_native.exe.runfiles_manifest out/my-measure/gnfs_native.exe.runfiles_manifest
$bin = (Resolve-Path out/my-measure/gnfs_native.exe).Path
$poly = (Resolve-Path polys/rsa129.poly).Path
bazel run //:timing_study -- --out out/my-measure/study --runs 3 --sample-every 16 -- $bin 114381625757888867669235779976146612010218296721242362562561842935706935245733897830597123563958705058989075147599290026879543541 --poly-file $poly --B 6000000 --lp 268435456 --k 2 --width 8192 --height 4096 --q-min 1000000 --q-max 1003000 --tiles 220 --relation-dir '{rels}'
```

実験バイナリをoutへコピーするのは、実行中のexeとBazelの再リンクがWindowsで競合するため。
コピーしたmanifestから元のBazel依存を解決するので、Bazelの出力を消した後は作り直す。
`--sample-every 1` の全件計測は分布確認に使い、そのoverheadも別に記録する。

## Windows / RTX 4090での結果（2026-12-02 JST）

計測対象はcommit `0baf3f5`、driver 617.42、NVRTC 13.0.2、WDDM、20 CPU threads。
実行ファイル・多項式・ソースのSHA-256、環境と正確なargvは
`validation/step4/results.json`、12 runの値は `sampled-runs.csv`。
ローカルの全log/JSONは `out/step4/`。計測前にもGPU使用率8%などの背景負荷があり、
他アプリを停止していない。idle条件や性能改善を主張する試験ではない。

### S3固定領域、1/16計測

RSA-129、上の220タイル。raw 32,460 / 一意32,437。全12実行で集合・証明書が一致し、
pending/dropは0、追加の同期は0。各セルn=3。

| 条件 | process wall中央値 [min,max] 秒 | native wall中央値 [min,max] 秒 |
|---|---:|---:|
| cold off | 21.304 [20.973,21.714] | 20.1209 [19.8124,20.6341] |
| cold on | 21.282 [20.713,21.310] | 20.0914 [19.5363,20.1060] |
| warm off | 2.965 [2.858,2.988] | 1.80251 [1.76920,1.81936] |
| warm on | 2.935 [2.890,3.083] | 1.80286 [1.76104,1.81561] |

warm native overhead **+0.019%**、process **−1.02%**。coldはそれぞれ−0.15%、−0.10%。
負値はばらつきであり高速化の主張ではない。暫定5%目標をこの領域・設定で満たした。
coldのNVRTC compile中央値は約18.2秒、warmでは0秒。native wallはFB生成後からの経過で、
最初のGPU初期化・NVRTCを含む。process wallにはFB生成・起動・最終出力も含む。

warm onのCPU検証中央値0.201秒、保存0.283秒。allocator reserved peakは各run
1,506,136,064 bytes（CUDA context/event等を含むプロセス全VRAMではない）。
H2D/D2H、requested peak、RSS/working set、queue待ち等の値と範囲はresults.jsonに残した。

GPU処理量の平均内訳（1/16の推定）はsetup 5.6%、sieve 49.5%、resieve 32.9%、
cofactor 8.6%、certificate 3.4%。全件計測でもsieve 54.4%、resieve 28.1%が上位で、
入力と範囲を固定する限り、次の局所最適化はこの2工程を先に調べる根拠になる。
16K幅でのfusedやM2全体の優先順位を、この8192幅の結果だけで確定しない。

### 全件計測と128bit補因子の分布

S3の全件計測もwarmで3回行い、各run 15,844 launchを測定。集合・証明書は1/16比較と一致。
native中央値2.008秒でoffに対し**+11.4%**。低overheadが必要な基準測定には1/16を使う。
全件計測の最大観測値は **8.866ms**。分位点は `kernel-distributions.csv`（各run・各kernel）を参照。

`tests/native_wide.py`の既知128bit補因子fixtureも全件で3回測定した。
`wide128.poly/json`と再生成用`make-wide-fixture.py`を保存した。全runで期待する証明書を回収し、
CPU補因子処理は0件。各run 48 launch、cofactor工程がGPU処理量の約99.85%。
`cof_wide_split` は各run 2 launchで、観測最大 **364.946ms**、暫定250ms予算を超えた。
この6 launchから長時間のp99を保証しない（各runのp99欄は実質max）。
M2向けにはwide cofactorの分割・予算が別の優先候補となる。

## 残る条件

- #46は未完了。追加の31分11秒の同時負荷試験とprocess中断後の再開は成功したが、
  128bit dispatchの分布目標は未達。実際のdriver reset後の復旧や他工程の試験も残る。
  レジストリやTDR設定は変更していない。追加結果は `validation/step4/wddm45/`。
- #44の収集側計測ゲートを整備し、WDDMのS3プロセスDedicated Usageを観測したが、
  短命プロセスを含む全生存期間のVRAM上限、工程別RSSの内訳、
  #42で不足している中規模後段の同一行列比較、M1/M2の全工程予算の承認は残る。
  このPRでは#44をCloseしない。後段の既存工程ログは引き続き利用する。
- CPUビルドと重なった最初の試行 `s3-all-events` は参考値のみ。
  最終結果はビルド・他の試験終了後の `s3-sampled-final`、`s3-full-distribution`、`wide128-full`。

## 電力が低い場合の調査順

消費電力を上げること自体を目標にはせず、同じ探索領域の証明書を維持したまま
native/process wallとrelations/sを改善する。`nvidia-smi` のGPU使用率は
カーネルが動いた時間の割合であり、SMの占有率や演算器の稼働率ではない。
ボード全体の電力には背景アプリも含まれる。4090の電力上限との差だけで改善幅を見積もらない。
並行実行中のevent区間には他ストリームやWDDMのスケジューリングの影響もあるため、
区間の最大値を単一kernelの排他的な実行時間と解釈しない。

順4の計測後、順5でまず同時inflight数を変え、GPUに仕事を供給する間隔と、
検証・保存・queue待ちを比較する。供給待ちが支配的なら順8の #3/#25 に関わる部分を前倒しする。
inflight差だけでは同期が原因と確定しない。#25の着手判定にはGPU timelineで
critical pathの同期/launch待ち10%以上を確認し、試作で工程10%以上またはE2E 5%以上の改善を示す。
inflightを増やしても頭打ちなら、S3でGPU処理量の大きいsieve（#1/#14）と
resieve（#15/#4）を先に調べる。SM occupancy、warp stall、実際のメモリ帯域等の
カーネル内指標はNsight等で別途確認する必要があり、使用率や電力から断定しない。
128bit補因子の長いdispatch（#46）は、効率化と並行して分割を検討する。

### 上限付きWindows検証の再実行

`tools.wddm_stress` はS3固定領域と既知128bit fixtureをそれぞれ単独で、
続いて同時に実行する。`--deadline-utc` は必須で、期限には自分が起動した子だけを停止する。
TDR設定の変更や他アプリの停止はしない。全件event計測は分布・安全性の確認用で、
通常の性能値とは分ける。`tools.gpu_validation_followup` は成功終了を待って、
プロセス強制終了からのshard再開と、計測offのinflight 1/3/6を各3回比較する。
後者も同じ絶対期限を指定する。意図的なdriver resetは発生させない。

```powershell
py -m tools.wddm_stress --binary out/step4/gnfs_native.exe --poly polys/rsa129.poly --wide-poly validation/step4/wide128.poly --cache out/step4/s3-sampled-final/warm-cache --out out/my-wddm --mixed-seconds 1860 --deadline-utc '<将来のUTC日時、例 2026-12-03T02:00:00+00:00>'
py -m tools.wddm_report --run-dir out/my-wddm --gpu-utc-offset-hours 9 --out out/my-wddm/report.json
```

プロセスメモリは別途 `tools/wddm_memory.ps1` でPDHのDedicated Usageを取得する。
WDDMではNVMLのプロセス別used_gpu_memoryが利用できない。
PDHの観測最大は生存期間全体のresident VRAM上限ではなく、短命プロセスを取り逃がす。
`tools/wddm_events.ps1` はSystemのDisplay/nvlddmkmイベントを指定時刻から照会し、
照会失敗と0件を区別する。0件でも、実際のdriver reset後の復旧を試したことにはならない。

`GNFS_DISPATCH_MAX_POINTS`でboundedの内部chunk上限を1〜33554432点へ下げられます。
既定は33554432点で、時間計測・観測上限は維持します。小さくしすぎるとlaunchと同期のoverheadが増えます。


## #44 完了時点の統合計測基盤・M1/M2 予算マニフェスト（2026-12-26 JST）

PR #95 反映後の現行 `HEAD` で、#44 の残条件（工程別 RSS 分離、WDDM プロセス VRAM 統合、非重複 12 工程 E2E 集計、チェックポイント再開オーバヘッド、M1/M2 予算マニフェスト固定、c130 同一行列 3 回中央値、#34 等の自動ゲート判定）を整備・実測した。

- **追加した計測機構**:
  - `src/main.cpp`: `factorbase()` 直後と収集完了後に `stage_rss stage=fb|collection` を出力し、FB と収集のホスト RSS を分離。
  - `tools/bench.py`: `--sample-process-vram`（Windows WDDM PDH / Linux NVML、短命プロセス時の上限非保証フラグ付き）と `fb_cache` / `staged_dataflow` / `budget_scheduler` / `stage_rss` パースを追加。
  - `tools/finish.py`・`tools/polyselect.py`・`tools/postprocess_compare.py`: `import` / `dedup` / `filter` / `la` / `sqrt` / `polyselect` の工程別 RSS・ディスク使用量と非重複 `collection_sieve_seconds`、および `--la-runs 3` の同一行列中央値計測を追加。
  - `tools/e2e_report.py`（`//:e2e_report`）: 非重複トップレベル 8 工程（`polyselect`, `fb`, `collection_active`, `import`, `dedup`, `filter`, `la`, `sqrt`）と重複する収集内ビュー（GPU 5 工程 work share・非同期 host スレッド）を厳密分離して `e2e_baseline.json` / `.csv` を出力し、#25 / #34 / #36 / #37 ゲートと M1/M2 予算適合性を自動判定。
  - `docs/budgets/m1-m2-budget.json`: M1（24 GiB 単一 GPU 実機検証済み）・M2 部分ベンチ（24 GiB）・M2 96 GiB 計画枠（`verified_on_hardware: false` を明示）の予算マニフェストを固定。
- **実測結果（`validation/issue44/`）**:
  - **計測オーバヘッド（`sample_every=16`, `n=3`）**: S3-8K 220 タイル cold `process +0.95% / native +0.97%`、warm `native -1.29%`（短時間 1.0s ランでは固定イベント生成 70ms が process wall +6.9% に乗る一方、定常 S3-8K 1,760 タイル 6.1s では **warm `process +2.60% / native +1.87%`** で 5% 目標を達成、関係式・証明書 SHA-256 完全一致）。
  - **WDDM プロセス VRAM & 工程別 RSS（S3-8K 1,760 タイル `auto`, `n=3`）**: allocator reserved peak **430.5 MB**、WDDM PDH Dedicated Usage **809.7 MB**（3/3 run 一致、`is_lifetime_upper_bound=false`）、FB RSS **19.3 MB**、収集 RSS **173.1 MB**。
  - **チェックポイント再開オーバヘッド**: 収集 440 タイル（220+220 再開）で関係式 SHA-256 一致・ロスト 0・再開差分 +0.28 s、c130 実 LA（`dim=200,059` 中断→`-ncr` 再開）でロスト反復 0・オーバヘッド **+0.33%**。
  - **c130 非重複 E2E（4,930.6 s）と M1 予算判定**: 全 8 予算項目 **8/8 PASS**（`compliant: true`）、#34 ゲート判定 **`defer_cpu_sufficient`**（LA 比率 **11.62% < 20%**）。
