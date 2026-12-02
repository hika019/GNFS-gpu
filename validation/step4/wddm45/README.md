# Windows WDDM追加検証（2026-12-02 JST）

所有者のGPU使用上限45分に対し、絶対期限を2026-12-02 02:28:36 UTC
（11:28:36 JST）に固定した。TDRレジストリ、電力上限、クロック、他アプリは変更していない。
GPU実行は02:23:41.813 UTCまでに終了し、上限の起点から約40分6秒だった。
RTX 4090 / WDDM / driver 617.42。初期ボードVRAM使用量2,735MiB、GPU使用率3%で、
背景負荷を含む。電力はボード全体、使用率はkernel稼働時間の割合でSM占有率ではない。

## 負荷試験

単独S3約62秒、単独128bit約60秒、同時負荷1,871.474秒（31分11秒）。
全件非同期event計測、warm CUBIN cache、CUDA driver disk cache無効、GNFS_PROFILE無効。
計2,606実行（単独S3 4、単独128bit 84、同時S3 62、同時128bit 2,456）。
全native exit 0、同じ種類内で全証明書hash一致、既知128bit証明書を全件回収。
計測drop/pending/追加同期は全て0。各runで同じ固定領域を再実行したもので、
実行間の件数を合算して新規relation数とはしない。

S3はRSA-129、B=6M、lp=2^28、k=2、8192×4096、q=[1000000,1003000]、
q-tiles=8、1760タイル。各回raw 64,177、一意64,153（region.json）。
128bitは親ディレクトリのwide128.poly、n=10763の既知fixture。
正確なargvと環境はstatus.jsonにある。これは高密度/長い補因子の限定的な試験で、
将来のFK/Krylov/Mksolや全入力の安全性を保証しない。

| 条件 | ボード平均電力 W | GPU使用率平均 % | native wall中央値 秒 |
|---|---:|---:|---:|
| S3単独 | 214.08 | 77.34 | 13.95625 |
| 128bit単独 | 76.79 | 50.63 | 0.45602 |
| 同時負荷 | 150.42 | 90.85 | S3 28.8748 / 128bit 0.49803 |

全件計測によるoverheadを含み、性能改善を主張する値ではない。
同時負荷のcof_wide_splitは4,912 sample、最大748.786ms。
2,456 run全てで最大が250msを超えたため、少なくともsampleの50%が250ms超であり、
この負荷のp99<=250msという暫定目標は未達。正確なpooled p99は再構成していない。
report.jsonのworst_run_p99_upper_msはrunごとのhistogram上限の最大であり、pooled p99ではない。
並行event区間は他stream・WDDMスケジューリングの影響を含み、排他的kernel実行時間とは異なる。

## メモリと復旧の限界

process-vram.csvはPDH Dedicated Usageの観測値。S3の観測最大は2,703,400,960 bytes。
短命の128bitプロセスは取得できず、全生存期間のresident VRAM上限の証明ではない。
最初のsamplerは短命インスタンスのinvalid値で停止したため、そのerrorと再起動前のstatusも保存した。
以後はinvalid sampleを数えて除外し、観測CSVを追記した。全工程別RSSの計測とは異なる。
report.jsonにはnativeプロセス全生存期間のpeak working setも別途記録した。

followup.jsonはprocess中断からの再開と、計測offでinflight 1/3/6を各3回比較する試験。
中断前の6 committed shardはhash/mtimeとも不変で、再開後の証明書は未中断のS3に一致した。
driver resetは意図的に発生させていないため、この結果をdriver reset後の復旧検証とはしない。
SystemのDisplay/nvlddmkm照会結果はdriver-events.json、照会時刻と可否も保存する。
01:43:36〜02:24:19 UTCの照会は成功し、該当イベント0件、打ち切りなし。
途中と終了後の照会ではSW power cap / HW thermal slowdownはNot Active、
両累積カウンタ0usだった。その他のclock理由は解釈せずCSVを保存した。

## 計測offでのinflight比較

同じS3領域で順序を1/3/6、6/3/1、1/3/6と変えて各3回実行し、全証明書が参照値に一致した。

| inflight | native wall中央値 [min,max] 秒 | process wall中央値 秒 | run平均電力の中央値 W |
|---|---:|---:|---:|
| 1 | 17.8146 [17.2409,18.2274] | 18.859 | 187.39 |
| 3 | 12.7047 [12.5183,13.0709] | 13.781 | 227.54 |
| 6（現行既定） | 12.0037 [11.7389,12.1329] | 13.110 | 238.78 |

1→6でnative wallは32.6%減るが、現行既定6に対する改善ではない。
inflightだけから内部同期が原因とは確定しない。次は#54でtimelineとkernel内部指標を取り、
#3/#25を前倒しするか、sieve/resieveを先に最適化するか判断する。
電力平均は起動・終了を含む各runのUTC区間に入る1Hzボードsampleから計算した。
sample数とばらつきはinflight.jsonに保存し、背景アプリの消費分を差し引いていない。

## 来歴と再現

- native source: 0baf3f57ea795f8430d82c0293d86e4a8f3daeb0。
  binary SHA-256: 3c292b89eafe13aa2842b9390290d35e785907f54eab9ce6907f2ec11cb3216e。
- status.manifest.git_commitは実行開始時のcheckout 6b29104であり、binary source commitとは異なる。
  実行時helperは未追跡だったため、git_dirty=falseはhelperを含む全ファイルのclean保証ではない。
  実際に実行したhelperのsnapshotをexecuted-*.py/ps1に保存した。
- stress実行版のwall_secondsはnativeログで上書きされる。runs.csvのprocess_wall_secondsは
  UTC開始/終了の差から復元した値。現在のhelperはnative/processを別名で記録する。
- gpu.csvとfollowup-gpu.csvの時刻はローカルJST、集計時のUTC offsetは明示的に+9時間。
- runs.csvは全runのscalar記録、report.jsonはkernel/phase集計、inflight.jsonは後続比較の集計。
  sha256.jsonはこのディレクトリの証跡のhash一覧。全shardと各runの生logはローカル
  out/wddm45-20261202/、out/wddm45-followup/に保持し、リポジトリには入れない。
- 再現手順はdocs/MEASUREMENT.md。新しい出力先と将来の絶対期限を指定する。

#44は工程別RSS、中規模同一行列の後段比較、M1/M2全工程予算等が残る。
#46は長いdispatchの対策と分布目標、実際のdriver reset後の復旧等が残るため、いずれもCloseしない。
