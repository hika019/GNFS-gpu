# Issue #46: watchdog向けdispatchプロファイル

`auto`はCUDAのkernel execution timeout属性を照会し、watchdog有効なら`bounded`にする。
logical tileを既定で最大2^25点の内部chunkへ分割し、長いECM/Brent探索はCPUへ渡す初期実装。
`GNFS_DISPATCH_MAX_POINTS`で1〜2^25点へ縮小できる。
GPUの探索回数を減らして棄却する処理ではなく、元のcofactor設定でCPU検証を続ける。
`throughput`は従来のGPU探索を明示的に選択する経路。

boundedでは全launchをevent計測し、最大64組のpendingでstream同期する。
観測1秒超またはdriver障害で新しいlaunchを止める。これは完了後の観測であり、
実行中kernelの中断やOS watchdogより早い停止を保証する機構ではない。
CUDA timeoutから同じcontextで再試行せず、新しいプロセスで確定済みshardから再開する。

## 短時間の実機検証（2026-12-07 JST）

RTX 4090 / WDDMで`dispatch_gpu`が成功した。128-bitの既知証明書をboundedでも回収し、
throughputとの全証明書一致、watchdogによるauto選択、上限を2^20に設定した2,099,200点の内部分割、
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

## 31分間の WDDM 混在受入試験と強制終了再開検証（2026-12-25 JST）

既定 WDDM TDR 設定を一切変更せず（`tdr_settings_changed=false`）、RTX 4090 / Windows 11 上で `bounded` プロファイルの 31 分間連続混在ストレス試験（`s3-solo` 60 秒 → `wide-solo` 60 秒 → `mixed` 1,860 秒）および強制終了からの安全再開試験を実施し、全受入条件を満たした（詳細 JSON: `validation/issue46/wddm-31m-bounded.json`）。

- **実装制約**: 128-bit 補因子分解を `Brent128Lane` チェックポイント付き `cof_wide_split{,8,4}_sliced`（既定 `wide_curves=4` / `wide_brent_steps=65536`）で短時間分割、64-bit `cof_brent_steps` 制限、FK タスク分割（`fk_max_tasks=2^20`）、および GF(2) SpMV / Krylov 向け `SpMvDispatchBudget` + チェックポイント可能チャンク実行を実装。既定 `bounded` は `timing=guarded` で全 launch イベント計測のオーバーヘッドを排除しつつ、`GNFS_KERNEL_TIMING=1` 時は全件計測 + `cuEventSynchronize` 維持 + `pending >= 192` 同期で動作する。
- **31 分間混在ストレス結果（2026-12-25 13:07:55〜13:41:08 UTC）**:
  - `application_stress_passed=true`、`no_driver_events_in_queried_window=true`（Windows System イベントログ `Display`/`nvlddmkm` 0 件）。
  - `mixed_seconds=1869.71 s`（31.16 分）、完了ラン数 `2,680` 件（`mixed/s3` 121 件・`mixed/wide128` 2,467 件・`s3-solo` 5 件・`wide-solo` 87 件）、全終了コード 0、全証明書 SHA-256 一致、128-bit 既知証明書全件一致。
  - 計測カーネル総数 `27,321,871` launch / サンプル欠落 `0` 件。
  - 全カーネル最悪 `max_ms = 90.487 ms`（上限 1,000 ms）、最悪 `p99_upper_ms = 90.487 ms`（上限 250 ms、`mixed/wide128: cof_wide_split_sliced`）。`wide128` 単独の `cof_wide_split_sliced` 最大時間は `36.269 ms`（`throughput` 非分割 `cof_wide_split` の `356.68 ms` から −89.8%）。`mixed/s3` の最悪 `p99_upper_ms` は `2.434 ms`（`max_ms = 48.730 ms`）。
- **性能差（既定 `auto(bounded)` vs `throughput`、3 回中央値、warm キャッシュ）**:
  - RSA-110（4K×2K, 4,000 タイル）: `auto` `8.31 s` vs `throughput` `8.40 s`（−1.1%、全 427,618 件 SHA-256 一致）。
  - RSA-129 S3-8K（1,760 タイル）: `auto` `7.28 s` vs `throughput` `7.17 s`（+1.5%、全 259,741 件 SHA-256 一致）。
- **強制終了からの安全再開試験（RSA-129 S3-8K, 200 タイル）**:
  - 36 シャード確定後にプロセスを強制終了し、新プロセスで同一 `--relation-dir` から再開。既存 36/36 シャードの SHA-256・`mtime` はすべて不変、最終 200 タイル 29,410 件の正規化関係集合は中断なし参照ランと SHA-256 完全一致（`ecfe7bd5f06c...`）。

## 過去の途中中断記録（2026-12-07 JST）

最初のhelperはNより前にprofile引数を置いたため、GPU初期化前に終了した。
`tools/wddm_stress.py`の引数順を修正し、unit testでNが先頭にあることを確認した。
この起動失敗を長時間試験の成功として数えていない。

続く2^20点上限での較正ではS3固定領域がnative wall 276.601秒かかった。
上限を2^25点へ変更した同一領域は13.8529秒、最長kernel 6.52083206msで、
証明書SHA-256は両方とも
`b7f0b2224c038864244e74cabd9667af11aa9fe8261f12584df53cca0f12931d`だった。
2^20較正は調整のため途中終了し、31分の受入試験には数えていない。
この2つの単発値はchunk上限の調整確認であり、旧コミットとの因数分解時間比較ではない。
較正ログはローカルout/wddm-retry-20261207/に保持する。

修正後の継続試験は2^25点上限、source a66da0bのnativeを使用した。
binary SHA-256は
`9e37af52fe37b0394140b525da2476382106d8ae0c109135186a85d245ca0111`。
起動時manifestのf0371b2/dirtyは調整コミット前の取得であり、prod差分は後にa66da0bへ保存した。
ストレス試験のS3固定fixtureと、後続の新規多項式によるRSA129完全因数分解の比較は別試験である。

## ユーザー指示で中止した継続試験

2026-12-07 16:30:34〜16:58:31 JST。solo 各60秒の後、混在試験を開始したが、
ユーザーが RSA129 を優先するよう指示したため途中で停止した。
混在区間は 1555.516 秒で30分未満。完了記録は3808件、
記録された最長 kernel は 15.320064 ms。完了記録の証明書照合・sample欠落チェックは成功。
停止時に実行中だった子プロセスの完了は主張しない。driver event照会は未実施。
interrupted-stress.json の application_stress_passed=false が正式な判定であり、
中断をドライバー障害や30分受入成功として扱わない。追加のWDDM試験は実施しない。
続くRSA129は最終指示により旧版だけを実行し、完全因数分解に成功した。
結果は ../rsa129-old-20261207/ に記録し、現行版との速度比は報告しない。
