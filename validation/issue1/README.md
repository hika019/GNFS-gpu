# #1 16K fused sieveの受入条件の検証完了

2026-12-03 JST。順5bで実装済みの16K fused sieveについて、当時未計測だったDRAM read/writeを測り、
最新master（PR #63マージ後、`8a1e6eb`）でも同じ論理領域の正しさ・収率を確認した。
元の設計・opt-in/区間幅比較は`validation/step5b/README.md`を参照。

## バイナリと条件

| label | 実装 | SHA-256 |
|---|---|---|
| old | 順5b前 `d8cedb5`、16Kは非fused | `3c292b89eafe13aa2842b9390290d35e785907f54eab9ce6907f2ec11cb3216e` |
| fused | 順5b `54cfb41`、8192列×2区間 | `5ec7ec5d58b61c071b8ba0b5c945c7baf9576774032843a1ce6f8c688e8a6e96` |
| current | 最新master＋本PRのopt-in診断、通常計測では診断off | `85d1910848dfd8673e3e773dba02f4149d080bf40799286ceaa08905ffa61ce9` |

old/fusedは既存の`validation/step5b/manifest.json`とhashを照合し、異なるバイナリならスクリプトが停止する。
Windows 11 / WDDM / RTX 4090 / driver 617.42 / NVRTC 13.0.2 / i9-10900KF / 約32 GiB RAM。
入力はRSA-129と固定poly、B=6M、lp=2^28、k=2、幅16384・高さ8192、q_tiles=2。
seed・cofactor予算は各バイナリの同じ既定値を使い、比較内で探索領域を変更しない。

## 全領域の定常収率・証明書

q=1000000..1003000の全440タイル、inflight=6、warm CUBIN cache、CUDA driver disk cache無効、
event・同期profile・bitmap診断はoff。old/fused/currentを交互順に各3回、warmupは集計外。背景アプリは停止していない。

| 実装 | native秒 中央値 [min,max] | process秒 中央値 | 一意relation/native秒 中央値 | reserved peak GB 中央値 |
|---|---|---:|---:|---:|
| old | 21.682 [21.478,21.689] | 22.810 | 4,127 | 7.446 |
| fused | 6.583 [6.534,6.765] | 7.773 | 13,594 | 4.627 |
| current | 5.523 [5.456,5.768] | 6.732 | 16,202 | 4.550 |

一意relation/秒はold→fusedで3.29倍。currentには後続のresieve・Entry・bitmap rank等の改善も入るため、
old→currentの差を16K fused単独の効果とはしない。全9 runでraw 89,539、一意89,485、
一意集合hash `43ac025888d910e5b295aef802d3f137d78142924938f04043adbe8a4f9861b3`、
順序付き証明書hash `f7c29295dd01b90897dec28fe9b86374b7dbb961c06747eda9076261a447b1f3` が一致した。
全コマンド・native/process wall・RAM/VRAM・hashは`ab.json`。

## DRAM read/write（残条件の計測）

Nsight Compute 2026.3.1のkernel replayで、各q開始値から最初の1タイルを同じ条件で計測した。
inflight=1、clock固定なし、cache-controlは既定all。全kernelの`dram__bytes_read.sum` / `dram__bytes_write.sum`を合計する。
GPU kernelのreplay条件の値であり、PCIeコピー・memset等を含む通常実行全体のバイト数やwall timeではない。

| q-min | old read / write GB | fused read / write GB | current read / write GB | 出力件数（全版一致） |
|---:|---:|---:|---:|---:|
| 1000000 | 8.617 / 5.137 | 0.986 / 0.445 | 0.747 / 0.303 | 282 |
| 1001500 | 8.620 / 4.993 | 0.980 / 0.305 | 0.738 / 0.333 | 295 |
| 1002900 | 8.582 / 5.894 | 0.986 / 0.337 | 0.793 / 0.463 | 236 |

GB=10^9 bytes。old→fusedでreadは約88.5–88.6%、writeは約91.3–94.3%減少した。
各q-minの全3版でrelation集合と順序付き証明書も一致。最新版のwriteが当時のfused版より増える点もあり、
後続変更すべてについてtrafficが単調減少するという主張はしない。
生CSVは`ncu_csv/`、kernelごとの値・実行条件は`ncu.json`。

## 実サイズexact mark bitmap・fallback

`GNFS_SIEVE_BITMAP_AUDIT=1`を追加した。成功したfused bitmapを、非融合の全点32bit scoreと
`wide_mark`の整数exact判定を含む経路で再生成したbitmapと全word比較し、最初の不一致でエラーにする。
診断offではこの参照のスコア配列・追加launch・同期は発生しない。診断onでは16Kタイルあたり
score 2本だけで1 GiB増えるため、速度・VRAM比較には使わない。fusedがfallbackした場合は検査行を出さず、
検証スクリプトはその実行を成功と扱わない。

上記3つの実サイズ領域で各4,194,304 word＝134,217,728点のbitmapが完全一致した。
診断on/offで出力証明書も一致し、fused fallbackは0。`audit.json`と`audit_logs/`に保存した。
これはGPUの独立した2経路の比較であり、全1.34億点をCPUで試し割りした試験ではない。
CPUとの独立照合は既存`--audit`を含む小規模テストで維持する。

S3固定220タイル（8192×4096、q_tiles=8）の同期profileでは、oldの`fused_bucket_fallback=5`に対し
fused/currentは0で、全版の7,988件の順序付き証明書が一致した（`fallbacks.json`）。
このprofileのwallは性能比較に使わない。16Kのoldは幅条件で最初から非fusedであり、これをfallback回数とは数えない。

## テストと受入判定

最終コードの`bitmap_gpu`・`fused_gpu`・`advanced_gpu`・`nvrtc_smoke`の4件がtest-result cacheなしで成功した。
`bitmap_gpu`には故意に異なるwordを渡すnegative testと、一致・空比較のsentinel保持を追加した。
`fused_gpu`には小領域と16K幅での全word照合を追加し、既存のCPU audit・spill・overflow fallbackも成功した。

#1の受入条件である同一領域exact mark一致、relation集合比較、fallbackとDRAM read/writeの減少、
定常unique relations/s改善を満たすため、マージ時にCloseする。Linux計測はClose条件に含めない。
#14の追加の局所化・表現案まで完了したという判定ではない。

```powershell
bazel build //:gnfs_native --build_python_zip=false
# exeとrunfiles manifestをout/issue1/current/へ保存してから実行
python validation/issue1/study.py --mode audit --current out/issue1/current/gnfs_native.exe --out out/issue1/repeat-audit
python validation/issue1/study.py --mode ncu --current out/issue1/current/gnfs_native.exe --out out/issue1/repeat-ncu
python validation/issue1/study.py --mode ab --current out/issue1/current/gnfs_native.exe --out out/issue1/repeat-ab --rounds 3
python validation/issue1/study.py --mode fallbacks --current out/issue1/current/gnfs_native.exe --out out/issue1/repeat-fallbacks
python validation/issue1/summarize.py validation/issue1
bazel test //:bitmap_gpu //:fused_gpu //:advanced_gpu //:nvrtc_smoke --build_python_zip=false --test_env=GNFS_NVRTC_CACHE=C:/Users/hikar/develop/GNFS-gpu/out/issue1/cache --test_output=errors --nocache_test_results --local_test_jobs=1
```

全出力先は新規directoryを使う。旧版は該当commitをbuildし、保存したexeとrunfiles manifestを`--old` / `--fused`で指定できる。
