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

これは受入条件の全達成を示す性能試験ではない。実サイズ16K×8Kでの旧poolとの比較、
変動候補数を伴う長時間収束、ボード/プロセスVRAM実測、別GPUやLinux、
driverのnative memory-pool対応照会と比較は残る。Issue #13を自動Closeしない。
