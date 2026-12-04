# inflight間のEntry共有の評価

PR #59マージ後のmaster `98fad00`を基準に、#16/#7の残りを評価する。
ブランチは`codex/inflight-entry-sharing`。

## 方式

- 完了済みqのデータを保持するLRUは設けない。共有indexはweak_ptrのみを持つ。
- 同じjob/FB identity、side、FB領域、格子基底4成分、幅、全special-q追加rootが一致する場合のみ共有する。
  job identityはpolynomial/FBの寿命を表す所有オブジェクトであり、ホストアドレス再利用による誤一致を防ぐ。
- Entry・例外表・trial prime/reciprocalと、原点0で構築したdense tableをimmutableとして共有する。
  dense座標の行原点はtileごとの小さなbufferに移す。通常のEntry係数はlo/j0に依存しない。
- producerが初期化後にCUDA eventを記録し、consumer streamはeventを待つ。
  共有元の算術エラーもtileへ転送する。
- 各stream leaseが読取り完了まで所有権を保持する。正常終了、分割、例外の経路を含める。
  内部分割では完了済みchunkの最新2側の表だけを次chunk用に保持し、古い幅の表を蓄積しない。
  同期に失敗した場合は未完了の参照をprocess lifetimeへ退避し、そのstreamを再利用しない。
- q_tiles=1か、inflight=1の場合は通常経路を通る。ただし内部タイル分割中は同じstream内で再利用できる。
  `GNFS_ENTRY_SHARING=0`で全共有を無効化し、比較対照にする。
- indexのmutexは公開と初期化を直列化する。常時計測の`entry_sharing`行にhit/build/bypass、
  lock_wait_ns、共有表のlive/peak bytesを記録する。profileは直列実行になるため、実際の並行hit/待ち時間は通常実行の値で評価する。
- 最後のreaderが完了した共有bufferは専用のcompleted poolに返し、streamをまたいで再利用する。
  未公開recordの構築失敗時は従来のproducer stream poolへ返す。専用poolにも通常のledger/trimを適用する。
- live/peak bytesは共有recordが保持するpool丸め後bytesの合計。tile個別のdense shiftや一時領域は含まず、
  GPU全体の予約量は既存のgpu_memory reserved_peakで確認する。最後のlive_bytes=0でもpoolのfree listは残る。

## 再現

基準binaryはPR59版、比較binaryは当ブランチの`//:gnfs_native`とrunfiles manifestを別ディレクトリへ保存する。
デフォルトは`out/step5d/selected/gnfs_native.exe`と`out/inflight/new/gnfs_native.exe`。

```
python validation/inflight/measure.py --mode ab --out out/inflight/short --include-off
python validation/inflight/measure.py --mode ab --out out/inflight/full --qtiles 8 --tiles 1760 --include-off
bazel test //:unit //:wide_unit //:advanced_unit //:cpu_e2e //:nvrtc_smoke //:inflight_gpu //:fused_gpu --test_output=errors --local_test_jobs=1
```

各processで同じRSA129 polynomial、FB B=6M、lp=2^28、幅8192×高さ4096、q=1000000..1003000を使用する。
ウォームアップ64tileを除外し、3回の比較を順序反転して実行する。全体時間はnativeのwall_seconds、
process wallには初期化・FB構築等も含む。通常実行同士を比較し、GNFS_PROFILE/GPU kernel replayの時間は混ぜない。
関係式・証明書の順序付きSHA256をq_tilesごとに検証し、inflight=1/4/6の出力一致も確認する。
結果は新規出力ディレクトリへ保存し、前回のrelation shardは再利用しない。

## 検証範囲

`inflight_gpu`は非monicのcubic、両chart、prime power、special-q、負の列原点を含むCPU独立監査・厳密監査を使う。
q_tiles=1/4/16 × dense mode=0/1/2 × 共有OFF/直列ON/複数streamON・OFF/内部chunk+例外表容量1の45条件。
stream利用数、chunk分割、例外fallback、chunk再利用hit、全process終了時の共有live=0を確認する。
通常の並行共有hitはS3計測でも確認し、小規模試験のスケジュールに依存するhit率を固定しない。
Linux・他GPU・全16K領域の性能、および強制的なCUDA OOM/同期エラー注入は未検証。

## #16の受入条件との対応

- sizeof・normal/exception比・load transactions・圧縮による例外再計算数：PR #59の`validation/step5d/README.md`参照。
  GPUの16/28-byte表現は今回変更しない。
- row/weight/hit同値：既存の独立CPU単体試験に加え、今回の共有ON/OFFの厳密監査と同一certificate比較で確認する。
- entry lifetime・実予約bytes：上記のstream所有権、完了済みpoolと当ディレクトリの計測記録で確認する。
- inflight複製：同じbasis・同じroot群だけを共有。異なるq/rootの表は独立のままとする。

#16はPR #59と本変更を合わせて圧縮・inflight重複削減の対応とする。
#7の完了済みqをまたぐ永続cacheは引き続き未採用。resident mutexの保護範囲縮小や異なるqのblock単位消費は未実施で、
全体高速化や全VRAM予算管理（#13）の完了とは扱わない。

## 実測結果（2026-12-03 JST）

PR59版SHA256: `c8f69787fa54ef0f7c485428bc5990f243e00eec669493505ee8f0f29a6cf6a6`。
採用候補SHA256: `c118c4a1d5640d340df11b71ea01b572b27b11faf602ad6c3548304b6e81515d`。
全runのmanifest・argv・binary hash・集計値は`measurements.json`に保存した。

| q_tiles・領域 | PR59 wall秒 中央値[min,max] | 共有版 wall秒 中央値[min,max] | 共有hit率（3 run） |
| --- | --- | --- | --- |
| 1・実際220tile（上限256） | 1.07552 [1.06347,1.11642] | 1.05400 [1.04513,1.09323] | bypass |
| 4・256tile | 1.13335 [1.11393,1.14907] | 1.14221 [1.13115,1.15075] | 67.38..69.14% |
| 16・256tile | 1.07968 [1.06992,1.09197] | 1.08338 [1.07579,1.41105] | 86.52..90.23% |
| 8・S3全1760tile | 6.61531 [6.58567,6.76090] | 6.61710 [6.57230,7.06463] | 82.98..83.49% |

S3のside table要求3520回に対し、実構築は581/593/599回、共有hitは2939/2927/2921回。
同一basisのEntryとtrial tableの重複構築を約83%除けた。全体時間は範囲が重なり、速度改善とは判定しない。
q_tiles=1は全440 side要求でbypassし、event・index用ロック・共有表は作らない。
共有版のinflight=1は全条件でbypass、inflight=4/6と順序付き証明書が一致した。

S3 pool予約peakの中央値は1,252,263,424→1,252,651,520 B（+388,096 B、約0.03%）。
requested peak中央値は702,880,612→682,093,832 Bだがスケジュール依存で範囲が重なる。
q_tiles=16短領域では予約peak中央値1,252,155,904→1,234,563,584 Bだったが、
S3全体のVRAM削減とは主張しない。
共有record peakはS3の3runとも101,160,960 B、全run終了時liveは0。
S3のindex mutex総待ち時間は51.25/56.71/70.50 ms（複数host threadの合計。wallへ加算できない）。

同一最終binaryの共有OFF対照はS3中央値7.46424 [7.07745,8.52196]秒だった。
PR59基準との時間差もあるため、このON/OFF差だけで全体高速化を主張しない。
初期案のstream別poolでは共有表の返却先が偏ったため、最終版は完了済み共有表専用poolを使う。
初期案の値と最終版の値は混ぜていない。

S3の順序付きcertificate SHA256は基準・共有ON/OFF・inflight=1/4/6で全て
`fd2c062296e5275513d4a52d5b7ed1082a3c3a70064072e40e2fa1b40d8d7ca5`。

```
python validation/inflight/summarize.py --short out/inflight/completed-short --full out/inflight/completed-full --out validation/inflight/measurements.json
```

最終版の上記Bazel試験は7件成功（4件cached）、185.687秒。
再実行した`inflight_gpu`104.9秒（45条件）、`fused_gpu`50.9秒、`nvrtc_smoke`23.0秒。

## #7の受入判定の追補（2026-12-04 JST）

上記はPR #60時点の記録。PR #64後の追加計測ではraw構築数・生成root数・resident lock待ち/保持時間も記録し、
q_tiles=1/4/16と内部分割の比較、および未計装masterに対するq_tiles=1の非退行確認を完了した。
#7の受入条件は満たす。永続cacheとresident lock範囲縮小は未採用の改善案で、Closeの必須条件ではない。
結果・VRAM増加と時間の限界・再現手順は [../issue7/README.md](../issue7/README.md) を参照。
