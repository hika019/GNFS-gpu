# #18 bitmap rankの一時配列・末尾要素の除去

2026-12-03 JST。基準master `1075781`（PR #62マージ後）。Windows WDDM / RTX 4090 / driver 617.42、
i9-10900KF・20 logical processors・約32 GiB RAM。条件とbinary SHA-256は`ab.json`に記録した。

## 実装と不変条件

bitmap wordを直接popcountし、128 wordのblock内exclusive scanを行う`bit_scan_block`を追加する。
従来の`wc`配列を作らず、rankはbitmapと同じword数だけ確保する。総候補数は再帰scanの最上段から別scalarへ出す。
入力bitmapと出力rankを重ねず、各blockは自分のwordだけを読み、block totals・offsetsは別bufferに保持する。
同一stream上のlaunch順序と既存Poolの寿命規則を維持する。

16K×8Kのrank+wcは、末尾1要素を含む2冪丸めで32 MiB×2だった。
変更後のrank本体は16 MiBで、別途小さいblock totals・offsets・countが必要。S3は8 MiB×2からrank本体4 MiBになる。
これは対象配列の配置の削減であり、プログラム全体のreserved peakが同じ量だけ減るという意味ではない。

rankの値、候補のrow-major順序、元タイルのpos、座標、cofactor seed、CSR参照は維持する。
Candidateの24-byte ABIとGPUから独立に計算した座標をCPUで照合するauditは維持する。
2段rank directory・4-byte Candidateは今回採用しない追加の実装案で、受入条件への追加ゲートにはしない。

## 境界・独立検証

`//:bitmap_gpu`は本番の`gpu_bitmap_rank`・`bit_rank`・`point`・`bits_list`を実行し、CPUの逐次popcount・prefix・座標式と比較する。
0/1/31/32/33点、scan block・再帰の境界前後、tail bit、全zero・全one・固定seed乱数を含む36ケースで成功した。
rankとcountの前後canaryも検査する。

最大論理タイルは65,535×65,537＝4,294,967,295点。実際にbitmapとrankをGPUへ確保し、
全zero・全one・交互bitでcountと境界を含むsampled rank/座標を検査した。全oneのcountはUINT32_MAX。
最大ケースの全候補リストは16 GiBになるため出力せず、候補順序の全件比較は524,289点までの小領域で行う。
負のorigin・負の(a,b)を含む座標式も比較する。ログは`bitmap_gpu.log`。

最終GPU回帰: `bitmap_gpu`・`advanced_gpu`・`fused_gpu`・`gpu128_unit`の4件がtest cacheなしで成功。
CPU CI 16件＋NVRTCの17件も成功（5件は有効なtest cache。NVRTCは本変更で別途fresh成功）。
これらにはCPU/GPU候補・残余・CSR証明書の独立監査、内部chunk、spill/queue境界、64/128bit補因子が含まれる。

## 同一領域の全体比較

RSA-129、固定poly、B=6M、lp=2^28、k=2、q=1000000..1003000、q_tiles=8、inflight=6。
S3は8192×4096の全1760タイル、16Kは16384×8192の全440タイル。旧新交互に各3回、warm CUBIN cache、event off。
各領域の全runで順序付き証明書hashが一致した。warmupと初回compileは性能集計から除く。

| 領域 | 旧 native秒 中央値 [min,max] | 新 native秒 中央値 [min,max] | 旧 reserved peak MB | 新 reserved peak MB |
|---|---|---|---:|---:|
| S3 | 7.124 [7.072,7.245] | 7.189 [7.100,7.393] | 1252.664 | 1252.650 |
| 16K | 5.120 [5.120,5.155] | 5.100 [5.065,5.101] | 4551.048 | 4550.983 |

MB=10^6 bytes。requested peak中央値はS3で603.165→680.708 MB、16Kで2686.080→2672.784 MB。
stream間の生存区間の重なりが変わり、requested peakはばらつく。全runの値・process wallは`ab.json`と`summary.json`に保存した。
既定6並列の全体reserved peak削減・end-to-end高速化は確認できない。採用理由はbitmap prefixの一時配列・launch・処理量の削減。
Poolが別工程のbufferに再利用するため、一工程の配置の削減は全体のreserved peak削減には直結しない。

## scan時間・L2 hit

別試験の64タイル・inflight=1・CUDA event全件計測では、全32bit scan関連kernel時間の合計が
S3で29.043→25.925 ms、16Kで34.011→28.153 msだった（`events.json`）。
この合計には他工程のscanも含む。event onのwallを上表の性能値と混ぜない。

Nsight Compute 2026.3.1、S3先頭1タイル・inflight=1・replay/serialize・clock固定なし。
bitmap prefixは最初の`bit_counts`/`bit_scan_block`から`bits_list`直前まで、bit_rank消費kernelは`walk`/`walk_fk`を集計する。
旧新とも145件の証明書が一致した。

| 指標 | 旧 | 新 |
|---|---:|---:|
| bitmap prefix launch数 | 6 | 5 |
| bitmap prefix GPU時間 | 34.688 µs | 25.600 µs |
| bitmap prefix L2 hit（launch別の範囲） | 50.66–93.36% | 50.60–92.49% |
| bit_rank消費kernel GPU時間（3 launch合計） | 570.048 µs | 566.336 µs |
| bit_rank消費kernel L2 hit（launch別の範囲） | 96.29–98.21% | 94.46–98.24% |

生データは`ncu-old.csv`・`ncu-new.csv`。DRAM read/writeとregister数もCSVへ記録した。
小さいreplay窓の結果であり、通常実行全体のDRAM traffic・速度を推定する値ではない。

## 再現と受入判定

```powershell
bazel test //:bitmap_gpu //:advanced_gpu //:fused_gpu //:gpu128_unit --build_python_zip=false --test_env=GNFS_NVRTC_CACHE=C:/Users/hikar/develop/GNFS-gpu/out/issue18/cache --test_output=errors --nocache_test_results --local_test_jobs=1
python validation/issue18/measure.py --old out/issue18/base/gnfs_native.exe --new out/issue18/new/gnfs_native.exe --out out/issue18/repeat-ab --rounds 3
python validation/issue18/measure.py --old out/issue18/base/gnfs_native.exe --new out/issue18/new/gnfs_native.exe --out out/issue18/repeat-events --mode events --inflight 1
./validation/issue18/ncu.ps1 -Binary out/issue18/base/gnfs_native.exe -Output out/issue18/repeat-ncu-old
./validation/issue18/ncu.ps1 -Binary out/issue18/new/gnfs_native.exe -Output out/issue18/repeat-ncu-new
python validation/issue18/summarize.py --ab validation/issue18/ab.json --events validation/issue18/events.json --ncu-old validation/issue18/ncu-old.csv --ncu-new validation/issue18/ncu-new.csv
```

全出力先は新規directoryを使う。old/newには各revisionでbuildしたexeとrunfiles manifestを保存する。
受入条件のrank/point復元、scan境界、CPU/GPU候補順序・CSR等価性、kernel時間・L2 hit・VRAM peak記録を満たし、#18をClose対象とする。
Linux計測はClose条件に含めない。2段rank・Candidate圧縮、他GPUでの比較、全体のVRAM予算enforcementは別の改善課題として残る。
