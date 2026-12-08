# Issue #13: bounded event pool (2026-12-07 JST)

RTX 4090 / WDDMで`bazel test //:memory_pool_unit //:memory_gpu`を実行。
小領域の回帰測定をsmoke.jsonに保存した。1/2/4/6 stream、強制fused fallback、
resieve slots無効化、1 MiB予算で全relation証明書が参照実行に一致した。
各実行は`--audit --exact-audit`。設定はtests/memory_gpu.pyに固定している。

1024×64の2 logical tileを`--all`で比較すると、通常poolのreserved peakは
10,910,464 bytes、1 MiB予算では1,014,016 bytes。予算不足40回、
eviction 1,170回、driver allocation OOMは0回。native wallは0.207171秒と
0.353271秒。予算指定時は直列化し、分割・再試行のコストを許容している。
異なる時点のrequested/live/reserved peakの差を瞬間的な断片化量とは解釈しない。

単体テストでは未完了eventの別stream再利用・eviction禁止、同一streamの再利用、
event記録失敗時の隔離、並行確保の上限、allocation失敗後の台帳、丸めoverflowを確認。
16 MiB+4 bytesのclassは従来32 MiBから17 MiBになる。
既存`unit / wide_unit / cpu_e2e / inflight_gpu`とbench parserの10テストも成功した。

通常poolは初期空きVRAMの80%を上限とし、resident FBと全streamの実確保を算入する。
cache watermarkは256 MiB（予算以下）。未完了cacheはevictionせず予算に残す。
CUDA event完了済みのblockを共有する実装を選択した。stream-ordered allocation APIへの
依存は追加していない。cuMemFree自体のdriver内部同期コストは計測分離していない。

上記は短時間回帰の記録。下記の長時間試験を追加したが、旧poolとの同条件A/B、
別GPU/OS、driver-native memory-pool APIの対応照会・比較は残る。Issue #13を自動Closeしない。


## 同一プロセスでの30分×4条件（2026-12-07 JST）

12:50:23〜14:50:36 JST、inflight 1/2/4/6を各30分実行した。
各条件のCUDA stream数もログから1/2/4/6と確認した。プロセスとpoolを維持し、
16384×8192・8192×8192を交互に実行する。各回128 logical tileで、通常fused経路と
bucket/list/spill容量1の強制fallbackを交互に使う。候補数は領域・q・経路に応じて変わる。
C++は公開前に全証明書の素数性・ノルムとの素因子積を検証する。
全点を独立CPUで篩い直す監査を、この長時間試験に含めたという意味ではない。

| inflight | wall秒 | バッチ数 | pool実確保peak GiB | PDH観測peak GiB | cache hit率 | 平均ボード電力W |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1806.172 | 195 | 1.134 | 1.461 | 85.69% | 127.3 |
| 2 | 1801.547 | 204 | 2.224 | 2.483 | 81.02% | 130.1 |
| 4 | 1803.843 | 211 | 4.279 | 3.653 | 75.67% | 130.6 |
| 6 | 1801.000 | 212 | 5.367 | 4.670 | 73.97% | 130.0 |

全822バッチで正常終了し、通常/fallbackの全証明書multisetが領域ごとの参照と一致した。
stream数をまたいだ参照ファイルのSHA-256も全件一致。反復領域のraw件数は
16Kで9816、8Kで5547であり、反復分を新規関係式として合算しない。
cache hit率はプロセス終了時のhits/(hits+allocs)、wallはFB再生成・検証・一時shard処理を含む。
電力は1Hzのボード全体の値で背景アプリを含み、強制fallbackが混在する試験の平均。
この表を通常収集の性能A/BやSM占有率の比較には使わない。

全条件でallocation OOM・budget retryは0。自動予算は18,042,218,087 bytesで、
resident FB・全stream・pendingを含む実確保peakは常にその内側だった。
各バッチ終了時のfree cacheは256 MiB以下へ戻り、requested<=live-rounded、
reserved=live-rounded+free-cachedの台帳関係も全サンプルで成立した。
処理中の累積peakはまれな同時確保の重なりで更新されるが、終了後の予約量は
パターンごとの範囲へ戻る。詳細な時系列と前半/後半の範囲はlong-samples.csvとlong-memory.json。
別時刻のpeak同士の差を瞬間的な断片化とは解釈しない。

PDHはサンプリング値で、CUDA poolのpeakと同時刻ではない。
cuMemAlloc予約量とWDDMの物理Dedicated Usageも同義ではなく、PDHの値が小さくても
pool台帳の誤りを意味しない。TDRレジストリ3項目は照会時に未設定で、試験では変更していない。

再現にはPR #72に追加するmemory_stressハーネスを使う。poolヘッダは本PRと同一で、
試験collectorはf0371b2のthroughput経路を使用した。実行したソースを
executed-memory-stress.cppに、コマンドとバイナリhashをlong-memory.jsonに保存した。
元の全ログ・ボードtrace・PDH CSVはローカルout/issue13-worktree/out/long-20261207/に保持する。

この試験の後に起動したWDDM helperは引数順の不具合でGPU初期化前に停止した。
その失敗を上記VRAM試験の失敗やWDDM負荷の成功として扱わず、修正後に別試行で実施する。
