# Issue #46: watchdog向けdispatchプロファイル

`auto`はCUDAのkernel execution timeout属性を照会し、watchdog有効なら`bounded`にする。
logical tileを最大2^20点の内部chunkへ分割し、長いECM/Brent探索はCPUへ渡す初期実装。
GPUの探索回数を減らして棄却する処理ではなく、元のcofactor設定でCPU検証を続ける。
`throughput`は従来のGPU探索を明示的に選択する経路。

boundedでは全launchをevent計測し、最大64組のpendingでstream同期する。
観測1秒超またはdriver障害で新しいlaunchを止める。これは完了後の観測であり、
実行中kernelの中断やOS watchdogより早い停止を保証する機構ではない。
CUDA timeoutから同じcontextで再試行せず、新しいプロセスで確定済みshardから再開する。

## 短時間の実機検証（2026-12-07 JST）

RTX 4090 / WDDMで`dispatch_gpu`が成功した。128-bitの既知証明書をboundedでも回収し、
throughputとの全証明書一致、watchdogによるauto選択、2,099,200点の内部分割、
再開時の確定済みshardの内容・mtime不変を確認した。smoke.jsonに各runの
launch/sample/drop数、kernel時間の最大値と分位点上界、CPU引継ぎ数を保存する。
これは短い回帰テストであり、30分以上の受入試験ではない。
smoke-concurrent.jsonは他のGPU回帰テストとの並行試行、smoke.jsonは単独の短時間回帰試行。
いずれも反復性能ベンチではない。
初回throughputはNVRTC cache miss、以降はhitなので、そのwall差を速度改善とは解釈しない。

`kernel_timing_unit`はwatchdog/手動profile選択、1000ms境界、模擬1001ms超過時の
エラーと計測slot回収を確認する。実際のTDRを発生させる試験ではない。
`wddm_unit`はp99上界250ms超・max1000ms超・sample欠落を不合格にし、
boundedの追加同期を正しく扱うことを確認する。

既存の`inflight_gpu / memory_gpu / native_wide_e2e / cpu_e2e / nvrtc_smoke`、
`kernel_timing_unit / wddm_unit / bench_unit`も成功した。

## 残る受入条件

- 新profileでの30分以上の高密度候補・長い反復・同時負荷とSystem event照会。
- 実際のtimeout/driver reset後の新プロセス再開。
- GPU ECM/Brentのcheckpoint可能な短いdispatchへの移行と性能評価。
- 極端なFK root密度、未実装のGPU Krylov/Mksol等への制約適用。

CPU引継ぎはworkloadによって性能が下がる。点数上限だけでは全入力のkernel時間を
保証できない。TDR設定やレジストリは変更しない。Issue #46を自動Closeしない。
