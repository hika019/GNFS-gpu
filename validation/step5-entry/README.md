# 順5入口: 低消費電力時のGPU効率調査（#54、2026-12-02 JST）

RTX 4090 / WDDM / driver 617.42。バイナリは順4と同じSHA-256
（3c292b89…、masterの`bazel build //:gnfs_native`）。warm CUBIN cache、CUDA driver disk cache無効、
event計測off、GNFS_PROFILE無効。背景アプリは停止していない。TDR・電力上限・clockは変更していない。
入力のhash、ツール版、nsys-repのhash/パスは`manifest.json`。

## 結論（提案、所有者の確認待ち）

S3では、定常状態のGPUは時間の約91%で何かを実行しており、空きは約9%。
空きは1タイル当たり約30回の短い隙間（中央値約10µs）に分かれている。
inflightを6から12に増やしても有意な改善はない。
GPU時間の約66%がsieve（fusedのbucket_walkだけで約50%）、約24%がresieve。
低電力は「GPUが待っている」ことより、カーネル自体の効率で説明される部分が大きい。
ただし、カウンタ権限がなく、カーネル内部（メモリ・atomic待ち等）は**未計測**。

- **最初: 5b（#14、#1と同じPR群）**。対象はS3でGPU時間の約64%を占めるfused sieve
  （bucket_walk＋row_pre_mark）のbucket表現と局所化。S3は8192幅でfusedが有効なので、
  #1の16K幅の部分はここでは測っていない。
- **次点: 5c（#15/#4）**。resieveのwalk/walk_fk/trial_hits/stripで約24%。
- **#3/#25は前倒ししない**。E2Eの待ち（GPUの空き）は約9%（推定範囲6〜11%）で、
  #25のゲート10%を明確には満たさない。1タイルの処理列では24〜27%がホスト往復だが、
  6本の並行で隠れている。sieveが速くなると、1タイル約0.6msの空きの割合が上がるため、
  5bの後に同じ手順で再測定する。
- VRAM・表現（#13、#16/#7、#17/#8）は、S3では制約になっていない
  （allocator reserved peak 2.35GB/24GB、OOM分割なし）。

## 測定方法

S3の全1760タイルを1回のnsysで記録すると、CUPTIのbufferが129個で尽き、約51万件が欠落した
（`out/step5-entry/nsys/s3-i6-dropped.nsys-rep`。解析には使っていない）。
原因は、タイルごとにstd::asyncで新しいOSスレッドが作られ、CUPTIがスレッドごとにbufferを持つため
（100タイルでCUDAを呼ぶスレッドが101本）。`--cuda-flush-interval`や`--delay`では解決しなかった。

そこで既存のshard再開機能を使い、参照runのshard（tile 0〜S−1）を新しいrelation-dirに置き、
`--tiles S+100`で100タイル（S=0、800、1600）だけを処理してトレースした。
コード変更はしていない。全区間で欠落0、生成shardは参照runと一致（`# Total`のフッタを除く）。
窓は、21本目のタイルスレッドがCUDAを最初に呼んでから最後のタイルスレッドが呼ぶまで
（パイプラインが満ち、streamごとのpoolが温まった後の80タイル）。

`analyze_nsys.py`がSQLite出力から、GPUの稼働（kernel・memcpy・memsetの和集合）、隙間、
並行kernel数、各タイルスレッドのAPI状態、タイルごとの処理列の内訳、kernel別の構成を集計する。
起動構成（grid/block/register/shared）から理論occupancyと「波の充填率」を出すが、
これは静的な上限であり、achieved occupancyではない。

## S3の結果（inflight 6、定常の窓）

| 区間 | GPU稼働 | 空き | 隙間/タイル | 隙間の中央値 | 並行kernel数（稼働時の平均） | ちょうど1本の時間 |
|---|---:|---:|---:|---:|---:|---:|
| tile 0〜99 | 91.8% | 8.2% | 30.0 | 9.2µs | 1.58 | 54.8% |
| tile 800〜899 | 90.8% | 9.3% | 34.6 | 10.5µs | 1.36 | 65.0% |
| tile 1600〜1699 | 90.9% | 9.1% | 31.5 | 9.5µs | 1.50 | 56.6% |

起動とdrainを含めたtile 0〜99の全体窓では稼働86.1%。
inflight 12（tile 800〜899）は稼働92.2%、1タイル6.91ms。inflight 1は稼働71.0%、1タイル10.0ms。

- **空きの時間の中身**（tile 800〜899）: 10〜50µsの隙間が53%、1ms超は11%。
  空いている瞬間に、少なくとも1本のスレッドがlaunch/memset/H2Dの発行中だったのが62〜72%、
  全スレッドがD2H/streamの同期で待っていたのが25〜34%、ホスト側コードは3%以下、cuMemAllocは1%以下。
  空いている時間の27〜29%は、生存しているタイルが6本未満
  （メインスレッドが最古タイルの検証・保存中）。ただしinflight 12でも改善しない。
- **CPU側**: メインスレッドは時間の大半をfuture待ちに使う（計測offの通常run、
  native 11.64sのうちqueue待ち7.45s、検証0.66s、保存3.25s）。タイルスレッドの時間の87〜89%は
  同期API（D2Hまたは`cuStreamSynchronize`）の中で、GPUの処理を待っている。
- **同期とlaunch**（1タイル当たり）: launch 67、memset 22、H2D 12、D2H 27、
  `cuStreamSynchronize` 28。D2Hはpageableメモリ宛てのため、それ自体が直前の処理を待つ。
  100タイルの短いプロセスではcuMemAllocが1タイル約3.7回（pool温め）入る。
  API時間はnsysの計装を含む（例: cuLaunchKernel平均約49µs）。計装なしの値は未計測。
- **転送**: 1タイルH2D約153KB、D2H約480〜520KB、GPU上のコピー時間は1タイル約0.1ms（稼働の約1.5%）。
  1760タイル全体ではH2D 50.1MB、D2H 815.7MB（ネイティブのログ）。
- **1タイルの処理列**（寿命36.6〜38.0ms）: 自分のkernelが実行中24〜27%、
  他streamの後ろで待機中49〜52%、どちらでもない（ホスト往復）24〜25%。
  inflight 1ではホスト往復が26.9%で、そのままGPUの空きになる。

### kernelの内訳（kernel時間の合計。並行分は重なる）

工程別: sieve 65.9〜66.5%、resieve 23.3〜24.9%、cofactor 7.6〜8.5%、setup 1.3〜1.4%、
certificate 0.3〜0.4%。並行のないinflight 1でもsieve 66.2%、resieve 22.8%。
順4のevent推定（sieve 49.5%、resieve 32.9%）と違うのは、event区間には他streamの後ろで
待つ時間も入るため。kernel単位の値はnsysの方が実行時間に近い。

| kernel（tile 800〜899） | 割合 | 中央値 | grid（中央値） | block | register | 理論occupancy |
|---|---:|---:|---:|---:|---:|---:|
| bucket_walk（sieve） | 49.6% | 266µs | 38,754 | 128 | 34 | 100% |
| row_pre_mark（sieve） | 13.9% | 693µs | 4,096 | 512 | 44 | 67% |
| walk（主にresieve） | 12.3% | 447µs | 38,754 | 128 | 37 | 100% |
| walk_fk（resieve） | 7.4% | 253µs | 165,389 | 128 | 37 | 100% |
| cof_coop（cofactor） | 7.3% | 650µs | 85 | 896 | 72 | 58% |

全kernelでregister spill（local memory）は0。上位kernelはgridが十分大きく、
理論上はGPU全体を埋められる。それでもSM clockは最大boost付近（中央値2685MHz）、
電力は約247Wにとどまる。bucket_walkはhitごとにgate bitmapの読み出し、
行カウンタへのglobal atomic、bucketへの散らばった書き込みを行う。
メモリ・atomic待ちが原因という推定はコードからの推測で、計測では確認していない。

## inflight 6と12（計測offの通常run）

順番を6/12、12/6、6/12と入れ替えて各3回。全6回で証明書hash（b7f0b222…）と一意64,153件が参照と一致。

| inflight | native wall 中央値 [min,max] 秒 | process wall 中央値 秒 | 定常ms/タイル | 平均電力 W | GPU使用率 % |
|---|---:|---:|---:|---:|---:|
| 6（既定） | 11.6405 [11.6054,11.6608] | 12.724 | 6.496 | 246.7 | 91.4 |
| 12 | 11.4919 [11.2686,11.6730] | 12.597 | 6.371 | 252.1 | 90.6 |

12/6の比は0.987。範囲が重なるため、改善とは主張しない。
allocator reserved peakは6で2.35GB、12で4.68GB。
clock event reasonsは0x400のみ（解釈しない。SW power cap 0x4ではない）。
同じ日の別セッションで取った基準3回（`baseline-s3-inflight6.json`）はnative中央値
12.2519 [11.8129,12.4365]秒。セッション間で約5%ずれるため、比較は交互に並べた同一セッション内で行う。

## 128bit fixtureの結果（S3とは別の結論）

1タイル（8候補）の寿命366msのうちGPU稼働98.4%。kernel時間の99.98%が`cof_wide_split`
（2回、最大357.5ms）。grid中央値6.5ブロック×32スレッド、126 register/スレッド、
理論occupancy 33%。実際に載るwarpはGPUのwarp枠の約0.1%。
「GPUは使用中だがSMはほぼ空」で、順4の76.79W・使用率50.63%はこれで説明できる。
仕事量（候補数）が小さいことが原因で、S3のスループットの問題とは別。
長いdispatchの分割は#46、128bit表現の圧縮は#17/#8の扱いで、ここでは優先順位を決めない。

## 測れなかったもの

- Nsight Computeとnsysの`--gpu-metrics-devices`は`ERR_NVGPUCTRPERM`（`ncu-permission.txt`）。
  管理者権限やレジストリは変更していない。achieved occupancy、warp stallの理由、
  DRAM・SM throughputは**未計測**。
- CPUのサンプリングとcontext switchは管理者権限が必要なため使っていない。
  CPUの状態はCUDA APIの区間と、ネイティブログの検証・保存・queue待ちから推定した。
- トレースは100タイルの区間で、全1760タイルではない。nsysの計装でAPI時間は長くなる。
  ただし定常の1タイル時間は、トレースあり6.67〜6.93ms、なし6.48〜7.01msでほぼ同じ。
- GPU稼働はCUDA API traceのsoftware計装によるkernel区間（WDDMではhardware traceが使えない）。
- 電力は背景アプリを含むボード全体。

## 再現

`executed/`は実際に使ったスクリプト。`gpurun.sh`はGPU実行の時刻を`gpu-time.csv`に記録する
（コピー時間等も含む、合計409.1秒）。

```bash
bazel build //:gnfs_native   # out/step5-entry/ にexeとrunfiles_manifestをコピー
out/step5-entry/gpurun.sh bench-s3-i6-off py -m tools.bench --out out/step5-entry/bench-s3-i6-off --runs 3 \
  --cache-state warm --warm-cache-dir out/step5-entry/warm-cache --kernel-timing off -- <exe> <N> \
  --poly-file polys/rsa129.poly --B 6000000 --lp 268435456 --k 2 --width 8192 --height 4096 \
  --q-min 1000000 --q-max 1003000 --q-tiles 8 --tiles 1760 --log-every 100 --relation-dir '{rels}'
out/step5-entry/s3seg.sh seg-i6-0800 800 100 6      # NAME START COUNT INFLIGHT
py -I validation/step5-entry/analyze_nsys.py out/step5-entry/nsys/seg-i6-0800.sqlite --depth 6
out/step5-entry/inflight.sh                         # 6/12の交互3回とnvidia-smiの100ms記録
py -I validation/step5-entry/export_results.py      # このディレクトリのJSON/CSVを作り直す
```

128bit fixtureは順4と同じ引数に`--relation-dir`を付け、`nsys profile -t cuda`で1回記録し、
`analyze_nsys.py --depth 1 --whole`で集計した。期待するrelation
`2,1:8000000b,80000407,800007d1,4000e58bb:25`を回収した。

| ファイル | 内容 |
|---|---|
| nsys-traces.csv / nsys-summary.json | トレースごとの集計（kernelは上位15） |
| kernels-s3-tiles800.csv / kernels-wide128.csv | kernel別の全行 |
| inflight.json | 6/12の各run、電力、証明書hash |
| baseline-s3-inflight6.json | 基準3回 |
| gpu-time.csv、manifest.json、sha256.json | GPU時間、来歴、hash |
| recheck_master.py / master-recheck-20261207.json | 現行 master (`c9c217e`) での S3-8K / S3-16K 再評価（WSL2 Linux、2026-12-07） |

---

## 追記（2026-12-07 JST）: 既存 Nsight Compute 結果の統合・現行 master での #25 再評価・#54 完了判定

PR #56 時点（2026-12-02）では `ERR_NVGPUCTRPERM` により未計測だった Nsight Compute 指標が、その後の順5c（PR #58）・順5d（PR #59）・#18（PR #63）・#1（PR #64）で実機取得されたため、既存 4 データセットを統合し、現行 `master`（`c9c217e`、PR #67 マージ後）で `#25` の着手ゲートを再評価して `#54` の完了条件を充足させる。

### 1. 既存 Nsight Compute（RTX 4090 / Windows WDDM / ncu 2026.3.1）統合結果

すべて kernel replay・clock 未固定の単発/少数タイル窓であり、通常実行全体の wall time や PCIe 込み転送量とは区別する。

| 出典 | 対象カーネル（条件） | achieved occupancy | DRAM read / write・L2 hit | 主な warp stall・所見 |
|---|---|---:|---|---|
| [validation/step5d/ncu-selected.csv](../step5d/ncu-selected.csv) | `bucket_walk` 6 launch（S3、16byte `DeviceEntry`） | `kind=0` non-FK: **92.6–93.2%**<br>`kind=1` FK: **23.7%**（grid 432）・**84.9%**（grid 2611）<br>`kind=2` rare: **7.2–7.7%**（grid 128） | 6 launch 計: read 17.30 MB / write 16.59 MB（launch 0 単独で write 15.94 MB）。global load sectors は旧 32byte Entry 比 −48.8%（32.17M→16.46M） | 40 regs/thread、spill 0。FK 群（grid 432）と rare 群（grid 128）で occupancy 低下・尾部偏り、non-FK で散乱 bucket write が集中（warp stall 内訳は同 CSV で未取得） |
| [validation/issue1/ncu_csv/current-*.csv](../issue1/ncu.json) | 16K 全カーネル 1タイル×3 q-min（PR #63 後 `85d19108…`） | —（同 CSV は時間・DRAM のみ） | **`row_pre_mark`**: **418–429 MB read** / 8.9–42.4 MB write（replay 時間の **33.0–39.6%**, 5.31–5.96 ms）<br>**`bucket_walk`**: 107–159 MB read / **225–305 MB write**（**32.7–44.1%**, 4.92–7.69 ms）<br>**`cof_coop`**: 0.34–3.83 MB read / 57.9–67.7 MB write（**5.8–11.3%**） | 16K の fused sieve 2カーネルだけで replay 時間の **72–77%** と DRAM トラフィックの大半を占有 |
| [validation/step5c/ncu-summary-r4.json](../step5c/ncu-summary-r4.json) | `dense_rows` / `wide_strip_csr` / `trial_hits`（`final3`、S3/16K） | `dense_rows`: **76.9–90.8%**<br>`wide_strip_csr`: **7.4–12.9%**（grid 68–220）<br>`trial_hits`: **67.8–83.0%** | `dense_rows` read 1.16–2.83 MB、`wide_strip_csr` read 1.06–2.63 MB（write 0） | `dense_rows`: `long_scoreboard` **15.8–42.3%**, `wait` **19.4–22.7%**, `branch` 8.9–14.5%<br>`wide_strip_csr`: `wait` **38.6–49.0%**, `long_scoreboard` **18.8–30.1%**（小グリッド＋メモリ/依存待ち）<br>`trial_hits`: `long_scoreboard` **27.4–33.2%**, `wait` **21.5–22.5%** |
| [validation/issue18/ncu-new.csv](../issue18/ncu-new.csv) | `bit_scan_block` / `scan_add32` / `walk` / `walk_fk`（S3、1タイル） | — | L2 sector hit: `bit_scan_block` / `scan_add32` **50.6–52.2%**、`walk` / `walk_fk` **94.5–98.2%** | bitmap prefix 5 launch 計 25.6 µs（16 regs/thread）、`walk`/`walk_fk` 36 regs/thread |

**低消費電力（~247W / 450W TDP）の原因統合**:
1. **S3 / 16K**: ホストの空き待ちではなく、カーネル内部の **メモリレイテンシ・scoreboard 待ち**（resieve/strip 系で `long_scoreboard` 16–42% ＋ `wait` 19–49%、16K の `row_pre_mark` で 418–429 MB read、`bucket_walk` で 225–305 MB 散乱 write）および **小グリッド／負荷偏りカーネルの低 achieved occupancy**（`bucket_walk` FK 23.7%・rare 7.2–7.7%、`wide_strip_csr` 7.4–12.9%）が主因である。上位カーネルの register spill は 0。
2. **128bit 補因子 fixture**: 既報告どおり `cof_wide_split` が grid ~6 block（理論 occupancy 33%、SM warp 枠の約 0.1%）で長く動く別問題。
3. **依然未計測の ncu 項目**: `bucket_walk` / `row_pre_mark` / `cof_wide_split` 固有の warp stall 内訳。

### 2. 現行 master（`c9c217e`）での工程比率と `#25` 着手条件の再評価

`#25` の着手ゲートは「対象工程の critical-path 同期/launch 待ち **10% 以上**、かつ試作で工程 10% 以上または E2E 5% 以上改善」。

#### (A) Windows ネイティブ WDDM の nsys 推移（クリーン環境）
- 順5b 前（[nsys-summary.json](nsys-summary.json)）: S3 GPU 稼働 90.8–91.8%（**空き 8.2–9.3%**）
- 順5b 後（[../step5b/nsys-new3-tiles800.json](../step5b/nsys-new3-tiles800.json)）: S3 GPU 稼働 92.8%（**空き 7.2%**）
- 順5c 後（[../step5c/nsys-r4/nsys-r4-final3-s3-800.json](../step5c/nsys-r4/nsys-r4-final3-s3-800.json), [../step5c/nsys-r4/nsys-r4-final3-k16-200.json](../step5c/nsys-r4/nsys-r4-final3-k16-200.json)）:
  - **S3-8K**: GPU 稼働 **92.13%**、**空き 7.87%**（隙間中央値 5.97 µs；空き時の 89.4% が submit、10.3% が sync）。1タイル寿命内のホスト往復 36.6% は 6 stream 並行で隠蔽。
  - **S3-16K**: GPU 稼働 **95.77%**、**空き 4.23%**（隙間中央値 7.84 µs）。
- 順5d・#60・#18・#64・#65 での Windows A/B（[../step5d/README.md](../step5d/README.md), [../issue18/README.md](../issue18/README.md), [../issue7/README.md](../issue7/README.md)）では、S3 native wall の変化は ±2% 範囲で、bitmap prefix launch も 6→5 へ減少しており、空き率が 10% を明確に超える構造変化は起きていない。

#### (B) 現行 `master`（`c9c217e`）の実測（WSL2 Ubuntu 26.04 + RTX 4090、driver 617.42）
再現スクリプト: [recheck_master.py](recheck_master.py)、結果: [master-recheck-20261207.json](master-recheck-20261207.json)（binary SHA-256 `43600a830574e53a…`、計測前 GPU util 4% / 21.3W / 空き 19.2 GiB）。全 run で Windows 参照と同一の順序付き証明書 hash（S3-8K: `b7f0b2224c03…`、S3-16K: `f7c29295dd01…`）および `pending=0 / dropped=0` を確認。

| 条件（warm CUBIN、timing off、n=3 交互） | native wall 中央値 [min,max] 秒 | reserved peak GB | D2H MB | 証明書一致 |
|---|---:|---:|---:|---|
| S3-8K 1760タイル `inflight=1` | 17.6035 [16.6299, 17.7049] | 0.223 | 815.8 | 一致 |
| S3-8K 1760タイル `inflight=6`（既定） | 9.0846 [9.0569, 9.4222] | 1.253 | 815.8 | 一致 |
| S3-8K 1760タイル `inflight=12` | 8.7809 [8.7494, 8.7986] | 2.387 | 815.8 | 一致 |
| S3-16K 440タイル `inflight=1` | 9.3262 [9.2666, 9.4794] | 0.772 | 1156.4 | 一致 |
| S3-16K 440タイル `inflight=6`（既定） | 6.0055 [5.8643, 6.0896] | 4.550 | 1156.4 | 一致 |

現行 `master` の工程別 GPU カーネル時間比率（`inflight=1` 全件 CUDA event、重複なし）:
- **S3-8K（220タイル）**: **sieve 56.1%**（`bucket_walk` 35.0%, `row_pre_mark` 19.3%）、**resieve 22.6%**（`walk_fk` 7.2%, `scan_*` 4.9%, `walk` 2.6%, `wide_strip_csr` 1.6%）、**cofactor 14.0%**（`cof_coop` 10.4%）、certificate 4.4%、setup 2.8%。
- **S3-16K（64タイル）**: **sieve 70.9%**（`bucket_walk` 36.3%, `row_pre_mark` 33.6%）、**resieve 17.4%**、**cofactor 8.3%**（`cof_coop` 6.6%）、certificate 2.1%、setup 1.3%。
- **注記（WSL2 環境差）**: WSL2 の WDDM 準仮想化経路では 1 launch/event あたりの API 往復が Windows ネイティブより大きい（S3-8K `inflight=6` で 9.08s 対 Windows 約 7.1s、1/16 event 計測 overhead も WSL2 で +9.9% 対 Windows +0.019%）。それでも `inflight=6→12` の差は −3.3%（VRAM 1.91倍）に留まり、Windows ネイティブの空き率判定に WSL2 値を流用しない。

#### 判定と残課題の引き継ぎ先
- **`#25`（GPU デバイス側制御）**: Windows ネイティブの GPU 空き率は S3 7.87% / 16K 4.23% で **10% ゲート未満**。現行 `master` でも sieve が 56–71% を占有しているため、**`#25` は前倒しせず順8据え置き**とし、`#14`・`#17` 完了後に再判定する。
- **残課題の引き継ぎ（`docs/ARCH-PLAN.md` へ反映）**:
  - `row_pre_mark` DRAM read（16K 418–429 MB）・`bucket_walk` 散乱 write（225–305 MB）・FK 低 occupancy（23.7%）→ **#14**
  - VRAM プール 2冪断片化・予算強制（16K reserved 4.55 GB 対 requested 2.67 GB）→ **#13** / **#27**
  - D2H 転送量（S3 815.8 MB / 16K 1,156.4 MB、reject 含む全 `no` 件転送）・残余幅圧縮 → **#17** + **#8**
  - 128bit `cof_wide_split` 低 SM 充填・WDDM 250ms 超過 → **#46** + **#17/#8** + **#5**
  - `cof_coop`（S3 10.4%）の片側短絡・`wide_strip_csr` 小グリッド低 occupancy（7.4–12.9%）→ **#6** + **#24**
  - ホスト同期/launch 往復削減 → **#25** / **#3**（順8据え置き）
- 以上により `#54` の完了条件（timeline＋ncu 内部指標による支配要因説明、同一証明書・再現データ保存、次段優先順位・前倒し要否の根拠確定と ARCH-PLAN 反映）を満たしたため、本 PR マージ時に **`#54` を Close** する。
