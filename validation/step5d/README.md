# 順5d: GPU Entryの圧縮とcache試作の評価

## 選定と結論

2026-12-03 JSTにclosed PRとopen issueを確認した。PR #58はmaster `069bf77`へマージ済みで、#4・#15はClosed。
PR #57/#56/#53の実装・計測方針とARCH-PLANの順5dを引き継ぎ、Openの#16・#7を評価した。
作業ブランチは`codex/arch-5d-entry-cache`。

採用候補は#16のGPU Entry圧縮。#7のimmutable cacheは実装・境界試験・実測まで行ったが、
S3全1760タイルでは中央値6.708→7.076秒（+5.5%）となったため本体には入れず、再現用patchに残す。
生成回数の削減をend-to-endの高速化とは扱わない。#7はOpenのまま。
#13（全VRAM予算）、#17/#8（残余幅）、#20の残りは別のOpen課題。

## 採用候補の表現と所有権

- 独立CPU参照と旧監査用の`Entry`は32 bytesのまま維持する。元のroot `r`はCPU監査で実際に使われる。
- GPUの通常rootは`p,mod,alpha,weight`の16-byte `DeviceEntry`。`alpha=slope*rowcoef mod mod`は64bit積で
  計算し、`step=mod,divisor=1`を暗黙にする。32bit値2個の積はuint64に収まり、weightの精度も変えない。
- 例外rootは全合同式フィールドを持つ28-byte `ExceptionEntry`に保存し、descriptorから参照する。
  weightは2048未満なので高bitをタグに使う。descriptorは例外rootについても16 bytes必要。
- 例外表の容量は最大256件、小さいFBではroot数の1/8（最低1件）。溢れたrootは元の`p,mod,r,projective`を
  descriptor内に保持し、消費時にその例外だけを厳密に再構成する。例外表の範囲外書込み・欠落・再確保は発生しない。
  元の生成時の算術エラーは従来どおりtileのerrorへ報告する。
  `GNFS_ENTRY_EXCEPTION_CAP=1`はこのfallbackを起こす診断用設定。
- 容量モデルは`16*全root数 + 28*例外表容量`。CPU Entry、FBRootとresident FBは変更していない。
  normal/exceptionの比率とpool丸め後bytesもprofileで数える。
- Entryと例外表はタイルのstreamに所有され、異なるstream間では共有しない。主Entryはresieve後に返却され、
  例外表はchunk終了時に返却される。poolの同一stream内再利用規則を維持する。
  countのD2Hはprofile時だけで、通常実行に例外件数取得の同期を追加していない。

## 正しさの検証

`advanced_unit`はprime power・両chart・例外determinant・負のorigin・32bit上限の法について、
packed Entryとoverflow時のroot再構成を、元のroot方程式から独立に検証する。

`entry_gpu`はq_tiles=1/4/16、dense判定3方式の各組で、通常容量・例外表容量1・6 stream・8候補chunkを
`--audit --exact-audit`で照合する。relation・証明書の順序と、normal+exception=生成root数、
複数streamの実使用、chunk分割を確認する。既存`fused_gpu`のspill/queue境界も実行する。

最終候補の検証: `//:unit //:wide_unit //:advanced_unit //:cpu_e2e //:nvrtc_smoke //:entry_gpu //:fused_gpu`
の7件すべて成功。`//:gnfs_native`のbuildも成功。CPUの変更のないテストにはBazelの有効なcacheを含む。

## 測定方法と再現

旧版はPR #58マージ時の実装（7b032bfと同じコード）、SHA-256 `2e866252b49e7d28be966474e9f0bab44be14167fb3901c44ce60bab464f13ef`。
比較はS3と同じ8192×4096、q範囲1000000..1003000、B=6M、lp=2^28、同じseed・cofactor予算。
旧新を同じセッションで交互に3回以上、warm CUBIN cache、event計測offで実行する。背景アプリは停止していない。
q_tiles別の比較は同じq_tiles内の旧新間のみ。短い比較は256タイル上限（q_tiles=1はq範囲が先に終わる）。
inflight=1/4/6も同じ証明書を確認する。profileの同期を含む時間は性能A/Bには使わない。

```powershell
bazel test //:unit //:wide_unit //:advanced_unit //:cpu_e2e //:nvrtc_smoke //:entry_gpu //:fused_gpu --test_output=errors --local_test_jobs=1
bazel build //:gnfs_native
# out/step5d/base と out/step5d/selected にexe・runfiles manifestを保存してから実行
python validation/step5d/measure.py --mode ab --out out/step5d/selected-ab
python validation/step5d/measure.py --mode ab --out out/step5d/selected-full --qtiles 8 --tiles 1760
python validation/step5d/measure.py --mode profile --out out/step5d/selected-profile
python validation/step5d/measure.py --mode profile --out out/step5d/selected-pressure --qtiles 4 --exception-cap 1
./validation/step5d/ncu.ps1 -Binary out/step5d/selected/gnfs_native.exe -Output out/step5d/ncu-selected
```

出力先は新規ディレクトリを指定し、既存のrelation・結果は上書きしない。

## 採用しなかったcache

`entry-cache-prototype.diff`を採用候補のsourceへ適用し、`tools/generate_device.py`を実行すると再構成できる。
`git apply --check validation/step5d/entry-cache-prototype.diff`で適用可能を確認した。
この試作はBazel target `//:entry_cache_gpu`を追加し、cache有効/無効・1 record eviction・複数stream・
内部chunk・例外表overflowをexact auditで照合済み（54組、成功）。

キーはimmutableな多項式/FB所有者ID、FB、基底、幅、side、special-q追加root。CUDA eventで生成完了を公開し、
readerのstream leaseで生存を保護する。強参照LRUはpool丸め後128 MiB・16 recordに制限。
q_tiles=1はcacheを通さず、内部chunkだけ弱参照で再利用する。これは全VRAM予算のenforcementではない。

試作SHA-256は`ce17cc00f590ce108661da3cd0140a57d27c6ad50aafcba6d7338dbafecf1db3`。
試作の測定はcacheを適用したバイナリを`--new`で明示し、profileは`--include-off`を付ける。
cacheで生成回数は減ったが、S3全領域のwallは悪化したため、速度改善・#7完了とは主張しない。
## 採用版の実測結果

採用版SHA-256は`c8f69787fa54ef0f7c485428bc5990f243e00eec669493505ee8f0f29a6cf6a6`。
`measurements.json`にmanifest、実行条件、全run、証明書hash、profileとncuの数値を保存した。

| 同一q_tiles内の短区間比較 | 旧 native 秒（中央値 [min,max]） | 圧縮単独 | 判定 |
|---|---|---|---|
| 1 | 1.07118 [1.06937,1.09781] | 1.06234 [1.06208,1.06635] | 今回の範囲で退行なし |
| 4 | 1.17683 [1.16373,1.54515] | 1.17539 [1.14433,1.18409] | 範囲が重なる |
| 16 | 1.12774 [1.12759,1.12867] | 1.11023 [1.09291,1.12550] | 今回の範囲で短縮 |
| 8・S3全1760タイル | 7.26221 [6.69461,7.32675] | 7.05186 [6.67644,7.23041] | 範囲が重なり、高速化とは判定しない |

各3回を交互に実行。異なるq_tilesの探索領域同士は比較しない。inflight 1/4/6の全runで、同じq_tiles・タイル数の
関係式と証明書の順序まで一致した。S3全領域のpool reserved peak中央値は
1,352,836,608→1,252,259,328 B（約100.6 MB、7.4%減）、requested peak中央値は762,280,220→649,916,224 B。
requested peakはstreamの実際の重なりによってばらつくため、1回の値を上限保証とは扱わない。

S3の64タイルprofileでは通常rootの割合は99.984%（q_tiles=1）、99.986%（4）、99.988%（16）。
1 side生成あたり平均root数413,072、Entryの要求bytesは旧13,218,304 Bから6,616,320 Bへ減る。
pool丸め後は旧16,777,216 Bから8,396,800 B（descriptor 8 MiB＋例外表8 KiB）へ減った。
CPUのEntry/FBRootとGPU resident FBのサイズを減らしたという結果ではない。

通常容量でoverflow扱いになったdescriptorはq_tiles=1の生成52,873,216 root中2件、4/16では0件。
容量1の診断では64タイルの7,388 exceptionのうち7,272 descriptorがinline root再構成を使った。
この件数はdescriptor数であり、各消費kernelの動的呼出し回数ではない。
別profile runでrow_pre_markは74.8→98.4 ms/64タイルとなり、再計算の増加コストも観測した。
同期profile・非交互の診断なので、これを通常実行のwall予測には使わない。

ncuはS3の先頭3タイル、最初の6回のbucket_walkを同じ設定で測った（serialize/replay、clock固定なし）。
rawは`ncu-base.csv`・`ncu-selected.csv`。両者の出力334件の証明書は順序まで一致。

| 指標（6 launch合計、registerは各launch） | 旧 | 圧縮単独 |
|---|---:|---:|
| global load sectors | 32,171,641 | 16,458,000（−48.8%） |
| DRAM read bytes | 24,092,032 | 17,300,608 |
| registers/thread | 40 | 40 |
| kernel時間 | 1.869 ms | 1.916 ms |

loadは減ったが、この小さなncu窓ではkernelが速くなったとは言わない。pipeline全体のDRAM trafficを測った結果でもない。
今回の採用理由はEntryの容量とpool予約量の削減であり、end-to-endの有意な高速化を主張しない。

## cache試作の実測と残る課題

試作の64タイルprofileでは生成回数は128→32（q_tiles=4、hit 96）と128→10（16、hit 118）へ減った。
強参照LRU peakは126,451,456 B・15 record（4）、84,300,800 B・10 record（16）で上限内。
mutex待ちの計測値はserial profileで14,900/15,500 nsであり、並行6 stream時の待ち時間とは扱わない。

S3全領域の交互A/Bは旧6.70847 [6.66231,6.80597]→試作7.07592 [6.96408,7.59889]秒。
これは採用版のA/Bとは別セッションの比較であり、両実験の絶対時間を直接比較しない。
cache単独の利益を確認できないため、#7はOpenのまま。#16のinflight間共有部分も本体には入れていない。
容量削減・row/weight/hit等価性の今回の範囲を超えて、Issue全体を自動Closeする判断はしていない。

未実施: 他の多項式・他GPU・Linuxでの性能比較、16K全領域のA/B、全体のVRAM budget enforcement、
動的な再構成呼出し回数のinstrumentation。既存の入力・幅を勝手に変えた高速化とはしない。
