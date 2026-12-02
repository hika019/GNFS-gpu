# 順5c: resieveの固定slot廃止と重複走査の削減（#15・#4、2026-12-02 JST）

## #15の追加修正（2026-12-03 JST、f45abf6からの作業差分）

7d502d7のGPU chunk分割に加え、`--audit`のCPU参照も分割する。従来はGPU側が分割しても、
CPU参照のscore・norm・rank・hit配列と証明書比較用のコピーは論理タイル全体を一度に保持していた。
現在は最大262,144点（`GNFS_CANDIDATE_CHUNK`が小さければその値）の参照chunkごとに、
候補座標・順序・残余・hit集合をGPUのCSRと直接比較する。行分割と1行内の列分割の両方で
論理タイルの座標へ戻して照合し、棄却数も全chunkの合計で比較する。
参照の作業領域が制限されるのであり、GPU結果のhost側バッチや関係式の出力サイズは別である。
`audit_reference chunks=... points_peak=... point_limit=...`で実際の上限を確認できる。

filter後のCSRも、filter前のhit数分を予約する代わりに、scan終端の実hit数を読み取り、
checked capacityで必要分だけ確保する。これは両sideそれぞれに短いD2H同期を追加するため、
以前の速度測定はこの差分の性能を保証しない。

以下の測定・完了判定は各節に記載した過去コミットのもの。特に「全領域audit未実行」は、
CPU参照の作業領域を制限した後でも、全領域を実測していなければ未実行のままとする。

再現は `executed/issue15-audit.ps1`（`bazel build //:gnfs_native`後）。既定はS3の1タイル、
`-All -Height 512 -Output out/step5c/issue15-all-audit`でGPU分割も発生する4,194,304点の
`--all --audit`を測る。出力先は新規ディレクトリを指定し、既存の結果は上書きしない。

回帰試験: `bazel test //:fused_gpu //:nvrtc_smoke //:cpu_e2e //:wide_unit //:advanced_unit --test_output=errors`
は5件とも成功。`fused_gpu`では8点・64点上限のaudit chunkをログで検証し、行分割と列分割、
`--all --audit`、32/64bit CSR、queue境界、filter後の実hit数減少を含む変種間で結果一致を確認した。

実測は `issue15-audit.json`（同一バイナリSHA-256 `2e866252…`）に保存した。
S3の1タイル（33,554,432点）の`--audit`はCPU参照128 chunk、各262,144点で完了。
RSS peakは348,823,552 B（過去の7d502d7は854,790,144 B）、GPU requested peakは163,030,668 B。
過去の145件の関係式・証明書と順序まで一致した（shard末尾の所要時間は比較から除外）。
4,194,304点の`--all --audit`もCPU参照16 chunkで成功し、RSS peak 220,512,256 B、
GPU requested/reserved peak 341,592,708 / 543,281,920 B、64件を検証した。
比較元は別の過去runなので性能A/Bではない。全領域のauditは未実行。

## 初回測定（cc0e8e4）

RTX 4090 / WDDM / driver 617.42、NVRTC 13.0.2、Bazel。比較は同じセッション内で
base（origin/master `f645603` の `//:gnfs_native`、SHA-256 5ec7ec5d…。順5bのnewと同じ）と
final（commit cc0e8e4、SHA-256 ebd3a9eb…）を交互に実行した。warm CUBIN cache、CUDA driver disk cache無効、
event計測off、GNFS_PROFILE無効、inflight 6（既定）。背景アプリは停止していない。
TDR・電力上限・clockは変更していない。来歴は `manifest.json`。

## 追補: #15・#4の完了条件の再実施（2026-12-03 JST）

所有者の指示で、#15・#4のタイトルと受入条件を一つずつ満たし、確かめ直した。コードはcommit 7d502d7
（`//:gnfs_native` SHA-256 1685e5a0…）。比較の基準は前と同じmaster f645603（5ec7ec5d…）。
この節が下の「受入条件との対応（厳しめに判定）」より新しい判断である。

### 変更内容（7d502d7）

1. **slotとCSRを同時に持たない（#15）**: CSRをinline slotのバッファの中に作る。countのscanでoffsetを作り、
   全候補で off[j] ≤ j×S（`csr_fits`）なら、候補jのinline hitをslot j×Sからoff[j]へその場で詰める（`slots_inplace`）。
   各blockは自分の候補タイルをshared memoryへ読み、ticket順に「読み終わり」を受け渡してから書くので、
   まだ読んでいないslotを上書きしない（最初の版は受け渡しが順序どおりでなく、S3の220タイル区間で
   証明書が変わった。順序つきに直して一致を確認し、複数blockを使う試験を`tests/fused.py`に加えた）。
   queueの組は詰めた後にCSRの残りへ置く。条件を満たさない・queueが溢れるときは、slotを解放してから
   count→scan→emitで作る。どの経路でもslotと別のCSRバッファが同時に存在しない。
   さらに、filterの直後に両sideのCSRをfilterを通った候補だけに詰め直し、候補数サイズのCSR（slotサイズの
   バッファ）をcofactorの前に解放する（前のsideのCSRは証明書に必要な範囲だけ残る）。
2. **CSR offsetの32bit化（#15）**: 1候補のhit数の上限 hcap = 64×L+64（Lはnormの32bit limb数。hitは
   normを割る異なる素数冪か、dense素数1個ずつ）について、nc×hcap ≤ UINT32_MAX なら32bitのcountとoffsetを使う。
   32bitのcountは書き込みのたびにhcapと比べ、超えたら64bitで数え直す（checked capacity）。
   それ以外は64bit。`GNFS_RESIEVE_WIDE_CSR=1`で64bitを強制、`GNFS_RESIEVE_HIT_CAP`でhcapを小さくして
   作り直しを起こす（どちらも診断用の環境変数。試験で使う）。
3. **bounded chunk（#15）**: 候補がchunk（`GNFS_CANDIDATE_CHUNK`、既定 2^21）を超えるタイルは行で分割する。
   `--all`は点の約0.61が候補になるため、篩う前に分割する。分割は既存のOOM分割と同じで、候補の順序と
   論理座標を変えない。
4. **dense trialの代わり（#4）**: dense素数（法 < w）の判定を、normの多倍長除算から、篩と同じ格子の
   行合同式に変えた。法pの根（divisor 1）は行yで x ≡ A·y+B (mod p) に当たるので、候補(x,y)を32bitの
   乗算と剰余（Barrett、補正1回）で調べる。A・Bはタイルのentryから`dense_prep`がGPUで作る。
   合同式で扱えない根（divisor > 1）を持つ素数は、その素数だけ1回の除算で調べる。互いに素な点では
   1つの素数の根は高々1つしか当たらないので、各素数は高々1回記録される。

### 完了条件の判定

| # | 条件 | 判定 | 証拠 |
|---|---|---|---|
| 1 | 固定64 slotの廃止 | MET | 16 inline slot＋queue（cc0e8e4から）。`resieve-metrics.json` |
| 2 | slotとCSRの同時保持の廃止、前sideのCSRを必要以上に持たない | MET | CSRはslotバッファ内（in-place）、fallbackはslot解放後。filter直後に詰め直し。1タイルのresieve作業領域のpeak: S3 side 0 2.33 MB（masterの配置なら8.45 MB）、side 1 4.32 MB（9.84 MB）、16K side 0 5.19 MB（18.80 MB）、side 1 9.60 MB（21.96 MB） |
| 3 | 32bit offset（保証できるときだけ）、checked capacity、64bitを強制する試験 | MET | S3/16Kの全タイルで32bit（`csr_wide_tiles` 0）。`tests/fused.py`の csr-wide・hit-cap・hit-cap-count |
| 4 | hit分布・充填率・queue peak・CSR bytes・残余一致・overflowで欠落しない | MET | 下の表。queue容量ちょうど/1組不足の試験、`--audit`試験、全runで証明書一致 |
| 5 | `--all`とauditがbounded chunkでメモリ内に完了（S3全1760タイルと16K） | `--all`はMET、`--audit`/`--exact-audit`の全領域はNOT MET | `--all`: S3 1760タイル 499秒、requested 2.04 GB・reserved 3.17 GB・RSS 175 MB。16K 440タイル 590秒、2.05 GB・3.15 GB・198 MB。chunkなし（cc0e8e4）は2タイルで8.11 GB・14.23 GB。auditは下記 |
| 6 | 重複走査の削減 | MET | side 0のroot walk 0（bucketのrecordを1候補あたりS3 4.74、16K 3.75個走査） |
| 7 | dense trialのコスト削減（代案を実装しA/B） | MET | 行合同式: dense kernel時間 13.75→8.65 ms/100タイル（nsys、S3、A・Bをhostで作る中間版c3。最終版はGPUで作る）。wall（同じバイナリで交互3回）S3 6.880→6.370秒、16K 5.292→5.160秒。(a,b)合同式は13.06 msで採用せず |
| 8 | 候補ごとのroot walk・trial prime・fallback・重複率・残余一致（S3/16K、両side） | MET | 下の表（`resieve-metrics.json`の`per_tile`） |
| 9 | prime power・projective・special-qを含むexact auditでの比較 | MET（小領域） | `//:advanced_gpu`（--exact-audit）、`//:fused_gpu`（--audit、dense 3方式・chunk・in-place・32/64bit）。大領域は5のとおり |
| 10 | queue、dedup、FBのreciprocal、sparse hitの再利用 | MET（実装または数値つきで不採用） | queue・sparse hit再利用（side 0）は実装。side 1の再利用はVRAM約2倍で不採用。dedupとreciprocalは下記の測定で不採用 |

**5のaudit**: `--audit`はタイルごとにCPUの参照篩（`cpu_wide`）を全点で行う。S3の1タイルで175秒
（2タイル351秒、GPUのbackendは0.2秒。requested 0.16 GB、RSS 0.88 GB。cc0e8e4で測定）なので、
1760タイルでは約86時間、16Kは1タイルの点が4倍。`--exact-audit`は全点を6M以下の全素数（約41万個）で
試し割りするので、1タイル（3,355万点×2 side）で約2.8×10^13回の多倍長剰余となり、さらに桁違いに重い。
どちらもこの環境と時間で全領域を走らせることはできない。メモリは1タイル（1 chunk）単位で決まり、
タイル数では増えない（auditはタイルを1つずつ処理する）。auditの正しさは試験（小領域、prime power・
projective・special-q・chunk・in-place・32/64bitを含む）で確認した。最終バイナリ（7d502d7）でもS3の1タイルを
`--audit`で通し（175.9秒、requested 0.163 GB、reserved 0.238 GB、RSS 0.855 GB）、CPUの参照と一致し、
shardはcc0e8e4のaudit結果と同じだった。

**10のreciprocalとdedup**: stripで素数ごとに64bit除算を2回にした変種（`executed/diag4-strip-double-division.diff`）でも、
`wide_strip_csr`はnsysで15.24→13.36 ms/100タイル（差は測定のばらつきの範囲）で、除算は律速していない。
FBやCSRに逆数を持たせると根あたり8 B増えるため採用しない。dedupは、重複hitがside 0で0.10〜0.15%、
side 1で0.14〜0.21%なので、除ける仕事はstrip（約15 ms/100タイル）の0.2%程度、約0.03 ms/100タイル。
並べ替えの方が高いため採用しない。指数はhostもGPUも全部除く。

### 候補ごとの指標（GNFS_PROFILE、S3 220タイル / 16K 56タイル、7d502d7）

| 指標 | S3 side 0 | S3 side 1 | 16K side 0 | 16K side 1 |
|---|---|---|---|---|
| hit数（平均/p95/max） | 4.47 / 7 / 13 | 10.43 / 13 / 22 | 4.47 / 7 / 13 | 10.38 / 13 / 21 |
| dense素数のhit | 2.84 / 5 / 12 | 7.14 / 10 / 18 | 3.02 / 6 / 12 | 7.43 / 11 / 17 |
| sparse rootのhit（walkまたはbucketで当たった数） | 1.63 / 3 / 9 | 3.29 / 5 / 14 | 1.45 / 3 / 9 | 2.95 / 4 / 12 |
| walkしたsparse root数/候補（タイル平均/p95/max） | 0 | 115.6 / 295.4 / 419.1 | 0 | 14.7 / 38.1 / 41.9 |
| walkが数えた格子点/候補 | 0 | 5,252 / 13,412 / 19,027 | 0 | 2,296 / 5,941 / 6,531 |
| bucket record/候補 | 4.74 / 5.63 / 6.15 | 0 | 3.75 / 4.46 / 4.55 | 0 |
| denseの判定数/候補（全候補で同じ） | 根1,028（master: 素数1,028） | 根1,123＋除算1（master: 素数673） | 根1,900（1,900） | 根2,038＋1（1,227） |
| resieve fallback | 0 | 0 | 0 | 0 |
| 重複hitの率 | 0.145% | 0.208% | 0.101% | 0.139% |
| slot充填率（16） | 28.0% | 65.2% | 27.9% | 64.9% |
| queue peak/タイル | 0 | 10 | 0 | 22 |
| CSR bytes/タイル（32bit offset） | 159 KB | 333 KB | 868 KB | 1.81 MB |

root walkはタイル全体で1回行うので、候補あたりの値はタイルごとの比（walkしたroot数÷候補数）で、
その分布をタイルについて示した。denseの判定数は「行合同式の根の数＋除算する素数の数」で、
masterの試し割りは素数の数（各素数でnormを多倍長除算）。残余はhostが公開する全証明書で照合する。

### 速度（同じセッションでmasterと交互に各3回、`ab-summary.json`）

| 領域 | 指標 | master 中央値 [min,max] | 7d502d7 中央値 [min,max] | 比 |
|---|---|---:|---:|---:|
| S3 | native wall 秒 | 7.466 [7.441, 7.987] | 6.922 [6.665, 7.327] | 0.927 |
| | process wall 秒 | 8.642 [8.563, 9.078] | 8.021 [7.904, 8.433] | 0.928 |
| | 一意relation/秒 | 8,593 | 9,268 | 1.079 |
| | requested / reserved peak | 0.912 / 1.341 GB | 0.829 / 1.353 GB | |
| 16K | native wall 秒 | 6.346 [6.339, 6.400] | 5.341 [5.338, 5.957] | 0.842 |
| | process wall 秒 | 7.478 [7.475, 7.521] | 6.551 [6.492, 7.119] | 0.876 |
| | 一意relation/秒 | 14,100 | 16,754 | 1.188 |
| | requested / reserved peak | 2.524 / 4.627 GB | 2.805 / 4.650 GB | |

全12 runで関係集合と証明書が一致（S3 b7f0b222…、16K f7c29295…）。このセッションはmasterも以前より遅く
（S3 7.47秒、前回7.09秒）、ばらつきも大きい。比は同じセッションの中だけで比べる。
`--all`のchunkの等価性: chunkした最初の2タイルのshardは、chunkなし（cc0e8e4）の結果と一致した。

dense判定の交互A/B（7d502d7、`GNFS_RESIEVE_COORD=0`（試し割り）と既定の行合同式、各3回、`dense-ab.json`）:
S3 native 6.880 [6.408, 7.225] → 6.370 [6.307, 6.687]秒、16K 5.292 [5.268, 5.311] → 5.160 [5.075, 5.168]秒。
最初の版（A・Bをhostで計算）はS3で試し割りより2%遅かった（hostのmake_entryが1タイル数千回）。GPUで作る形に直した。

### 未計測・限界（追補）

- ncuは使えるようになったが、GPU予算の都合で今回は実行していない（DRAM bytes・occupancy・stallは未計測）。
- `--audit`/`--exact-audit`の全領域は上記のとおり実行不能。`--exact-audit`は大きいタイルでは1枚も実行していない（演算量の見積もりのみ）。
- 分割のしきい値（2^21候補）と`--all`の事前分割（点の0.61が候補）は、メモリの上限を決めるための値で、
  他の領域での速度は測っていない。
- GPU時間: 追補の分は3,533秒（約58.9分、中断で無効になったS3 `--all`の230秒と、CPUが主のauditのwallを含む）。合計は`gpu-time.csv`の5,259秒。

## 順0: masterでの再測定（5bの後の時間配分）

順5bと同じ手順（nsys、shard再開で100タイル、定常の80タイル窓）。kernel時間の合計に対する割合
（並行分は重なる）。GPUの空きは窓の壁時計に対する割合。

| 領域（窓） | sieve | resieve | cofactor | setup | GPUの空き |
|---|---:|---:|---:|---:|---:|
| S3（tile 800〜899） | 54.0% | **32.0%**（221.9 ms/100タイル） | 11.3% | 2.0% | 5.0% |
| 16K（tile 200〜299） | 59.0% | **34.5%**（764.9 ms/100タイル） | 5.7% | 0.7% | 3.2% |

resieveの内訳（S3、kernel時間の割合）: walk_fk 16.1%、walk 8.6%、wide_strip_csr 2.7%、trial_hits 2.2%、
wide_pack 1.1%、slots_csr 0.3%。16Kはwalk_fk 18.1%、walk 9.1%、trial_hits 3.8%、strip 1.5%。
resieveは15%を大きく超えるため、実装に進んだ。VRAMはS3でreserved peak 1.34GB/24GBで、制約にはなっていない。
同期プロファイル（GNFS_PROFILE、S3の220タイル）では1タイルの候補が平均7,278、
1候補あたりのhitはside 0で4.47、side 1で10.43。resieve fallbackは0回だった。

## 結論

| 領域 | 指標 | base 中央値 [min,max] | final 中央値 [min,max] | final/base |
|---|---|---:|---:|---:|
| S3（8192×4096、1760タイル） | native wall 秒 | 7.091 [7.058, 7.351] | 6.286 [6.229, 6.441] | 0.886 |
| | process wall 秒 | 8.263 [8.251, 8.592] | 7.401 [7.387, 7.682] | 0.896 |
| | 一意relation/秒（native） | 9,047 [8,727, 9,090] | 10,206 [9,960, 10,300] | 1.128 |
| | requested peak | 0.716 GB [0.715, 0.725] | 0.746 GB [0.632, 0.746] | 1.041 |
| | reserved peak | 1.341 GB | 1.355 GB | 1.011 |
| 16K（16384×8192、440タイル） | native wall 秒 | 6.433 [6.414, 6.493] | 5.217 [5.187, 5.546] | 0.811 |
| | process wall 秒 | 7.652 [7.636, 7.660] | 6.462 [6.328, 6.896] | 0.845 |
| | 一意relation/秒（native） | 13,910 [13,780, 13,950] | 17,150 [16,130, 17,250] | 1.233 |
| | requested peak | 2.524 GB | 2.522 GB | 0.999 |
| | reserved peak | 4.627 GB | 4.655 GB | 1.006 |

各セルn=3、順番はbase/final、final/base、base/finalの交互（`ab-runs-cc0e8e4.csv`、`ab-summary-cc0e8e4.json`）。
このセッションのbaseは順5bの記録より遅い（16Kで6.10→6.43秒）。比較は同じセッション内のbaseとfinalの間だけで行う。

- **等価性**: 12 runすべてで関係集合（数値順canonical (a,b)のSHA-256）と全タイル証明書hashが幅ごとに一致し、
  順5入口・5bの参照と同じ（S3: 一意64,153、証明書 b7f0b222…。16K: 一意89,485、証明書 f7c29295…）。
  GNFS_PROFILEの短い区間（S3 220タイル、16K 56タイル）でも、marked・hits0・hits1・filtered・cof_bothの数と
  証明書がbaseと一致（`experiments.csv`）。nsysの4区間も参照shardと一致（不一致0）。
- ホストは公開する全証明書でGPU残余とCPUの再計算を照合する（不一致なら例外）。auditのテストは下記。
- 128bit fixture（`validation/step4/wide128.poly`、`--all`）は期待どおり
  `2,1:8000000b,80000407,800007d1,4000e58bb:25` を回収した。
- nsys（finalの同じ窓）: resieveのkernel時間はS3で221.9→122.1 ms/100タイル（−45%、割合21.7%）、
  16Kで764.9→367.5 ms（−52%、割合20.6%）。S3はGPUの仕事が減ったため空きが5.0%→10.1%に増えた。
- requested/reserved peakはアロケータの値（CUDA context等を含むプロセスVRAMではない）。S3のrequested peakは
  run間で0.63〜0.75GBと揺れる（stream間のタイミング）。reservedの増加は1%前後。

## 変更内容

1. **side 0のresieveをbucketから作る（#4「sieveのhitの再利用」）**: fused sieveのside 0はside 1の生存点（gate）
   だけをbucketに書く。最終候補はgateの部分集合なので、bucket_walkがside 0のrecordと同じ位置に素数も書き
   （spillしたrecordにも）、resieveはこれを走査して候補のbitを確かめるだけにした（`bucket_hits`）。
   side 0のroot walk（walk/walk_fk）は無くなった。走査するrecordは1候補あたりS3で4.23、16Kで3.60。
   fused経路が使われないタイル（`--all`、幅4096未満、fused fallback）は従来のwalkのまま。
2. **side 0のbucket枠を1/8から1/32へ**: side 0のbucketは素数の配列と一緒にresieveまで生きるようになったため。
   1タイルで一番埋まったside 0 bucketは、新しい枠の平均11%（S3）・17%（16K）。満杯でもspillで正確に処理する。
   1/8のままだと、同じ大きさのブロックがstreamごとに1つ増え、reserved peakがS3で+8.6%、16Kで+9.3%増えた
   （中間版new3の交互A/B）。1/32でreservedはbaseとほぼ同じに戻った。
3. **固定64 slotを廃止（#15）**: 1候補あたりinline slot 16個と、溢れた(候補, 素数)の上限付きqueue
   （容量はmax(候補数, 1024)組）。1回の走査で数と内容を出し、溢れた組だけをqueueからCSRの残りへ置く。
   side全体の再実行は、queueが溢れたときだけ（count→scan→emitで正確に作り直す）。
   slotの領域は1候補あたり256 bytes → 72 bytes（slot 64 + queue 8）、72%減。C=100万なら244.1 MiB → 68.7 MiB。
   総数とqueue数は1回のD2Hでまとめて読む（1 sideあたりの同期は2回から1回）。
4. **粗い候補map**: 256点に1 bitの候補map（S3で16 KB、16Kで64 KB。ほぼL1に載る）で、ほとんどのhitを
   bitmap（L2）を読む前に捨てる。候補は全点の約2e-4。S3のpipelineでは差が出ず、16Kで約5%速い（下記）。

診断用の環境変数（CLIは増やしていない）: `GNFS_RESIEVE_SLOTS`（0でcount→scan→emit）、
`GNFS_RESIEVE_QUEUE_CAP`、`GNFS_RESIEVE_BUCKETS=0`（side 0もwalk）。

## 各変更の切り分け（GNFS_PROFILE、1タイルずつ同期、S3の220タイル、`experiments.csv`）

resieveのkernel合計秒（walk、walk_fk、trial_hits、strip、slots/queue、bucket_hits、coarse_bits、pack）。

| 版 | resieve 秒 | walk_fk | walk | 備考 |
|---|---:|---:|---:|---|
| base | 0.378 | 0.213 | 0.103 | 64 slot |
| capture＋slot 16（new3） | 0.250 | 0.123 | 0.054 | side 0のwalkが無くなる |
| 同、side 0もwalk（`GNFS_RESIEVE_BUCKETS=0`） | 0.392 | 0.216 | 0.105 | slot 16だけでは速くならない |
| final（粗いmapあり） | 0.224 | 0.104 | 0.037 | coarse_bitsを含む |
| 16K 56タイル: base → final | 0.287 → 0.150 | 0.130 → 0.062 | 0.101 → 0.026 | |

pipelineの交互A/B（各3回、`ab-steps.json`）:
- base→new3（capture＋slot 16、side 0は1/8）: S3 native 0.900、16K 0.899。reservedは+8.6%/+9.3%。
- new4（1/32）→new5（＝final、粗いmap）: S3は6.399 [6.363, 6.493] → 6.392 [6.240, 6.443]秒で差なし。
  16Kは2組計6回ずつでnew4中央値5.53秒、new5 5.25秒（2組目は範囲も重ならない: [5.457, 5.578] vs [5.231, 5.396]）。

## 否定的な結果・採用しなかったもの

- **resieveのwalk_fkを1 entry 1 threadに（5bのbucket_walkと同じ形）**: 0.2158秒（base 0.2126秒）で効果なし。元に戻した。
- **count→scan→emit（slotなし）**: side 1のwalkを2回行うため0.439秒（slot 16の0.249秒より76%遅い）。
- **slot 8・4**: queue容量max(候補数,1024)では全タイルでqueueが溢れ、作り直しで0.62秒。
  queueを大きくすればslot 16とメモリが変わらない。slot 64は0.253秒で16と同じ。
- **resieveをすべてFKに（境界=w）**: walk_fkが0.443秒になり大幅に遅い（小さい法はthreadが少なく偏る）。
- **side 1もbucketから作る**: resieveは0.248→0.103秒だが、bucket_walkが+0.078秒（素数を書く分）。
  1回ずつのpipelineでS3 6.29秒・16K 5.51秒（new3/new4と同程度）、requested peak 1.66GB/5.47GB、
  reserved 2.27GB/8.29GB（S3/16K）。メモリが倍近くになるため不採用。
- **同じ素数のdedup**: 重複hitの率はside 0で0.10〜0.15%、side 1で0.14〜0.21%。stripの1回の剰余に対して
  並べ替えの方が高いので実装していない（指数はhostもGPUも全部除いている）。
- **reciprocalの事前計算（strip）**: stripはkernel時間の2.5%（S3）で、未実施。
- 診断: candidate bitmapを読まない変種（結果は正しくない）でwalk_fk 0.122→0.082秒。粗いmapで0.104秒まで来た。

## #15・#4の指標（GNFS_PROFILE、final、`resieve-metrics.json`）

| 指標 | S3（220タイル） | 16K（56タイル） |
|---|---|---|
| 1候補のhit数 side 0（平均/p95/max） | 4.47 / 7 / 13 | 4.47 / 7 / 13 |
| 1候補のhit数 side 1（平均/p95/max） | 10.43 / 13 / 22 | 10.38 / 13 / 21 |
| slotの充填率（16 slot）side 0 / side 1 | 28.0% / 65.2% | 27.9% / 64.9% |
| queueに入った組（合計）/ 1タイルのpeak（side 1） | 652 / 10 | 553 / 22 |
| queueの容量（1タイル） | max(候補数,1024)＝約7,278組 | 約39,721組 |
| CSR bytes / タイル（offset 8B×(C+1)＋素数4B×hit）side 0 / side 1 | 188 KB / 362 KB | 1.03 MB / 1.97 MB |
| resieve fallback（作り直し） | 0 | 0 |
| 重複hitの率 side 0 / side 1 | 0.145% / 0.208% | 0.101% / 0.139% |
| side 0のroot walk | 0（record 4.23個/候補を走査） | 0（3.60個/候補） |
| side 1のroot walk | 変更なし（全sparse entryを1回） | 同左 |

baseの値は、hit数・重複・fallbackが同じ（候補とhitの集合が同一のため）。slot領域だけが256 B/候補だった。

## 受入条件との対応（cc0e8e4時点の判定。上の追補で更新）

- **#15**: hit数分布、slot充填率、queue peak、CSR bytes、GPU/CPU残余一致、overflowで欠落しないこと
  （queue容量をpeakちょうどにすると作り直しなし、1組少ないと作り直しで同じ結果。`tests/fused.py`）は満たす。
  **未達**: `--all`とauditの「bounded chunkでメモリ制限内に完了」は、slot領域が72%減ったことと既存のOOM分割に
  頼っており、大きな`--all`領域では確かめていない（テストは小さい領域）。CSR offsetの32bit化は行っていない。
  slotとCSRの同時保持は残る（slotが小さくなっただけ）。このためCloseの条件は全部は満たしていない。
- **#4**: fallback頻度（0）、重複率、残余一致、prime power・projectiveを含むaudit（`//:advanced_gpu`、
  `//:fused_gpu`、--audit/--exact-audit）は満たす。side 0のsieve hitの再利用、overflow候補だけの再処理は実施。
  **未達**: dense trial（trial_hits、kernel時間の2〜4%）の削減、reciprocal、dedupは未実施。
  root walk数とtrial prime数は、候補あたりの正確な数としては数えていない（side 0がwalk 0になったこと、
  trial listは変更なし、だけを示す）。
- 次の候補（提案）: resieveは20%前後まで下がり、S3ではGPUの空きが10%に増えた。sieve（bucket_walk 38〜40%、
  row_pre_mark 22〜30%）が再び最大で、5bで未解決のFK群のatomicとrow_pre_markが次の対象。
  S3では空きが#25のゲート10%付近に来たため、#3/#25の再評価も候補。

## テスト

CPU CIの全項目（`.github/workflows/cpu.yml`の16件と`//:nvrtc_smoke`、`//:gnfs`のビルド）と、
GPUの`//:advanced_gpu`・`//:gpu_e2e`・`//:fused_gpu`はすべて成功。`//:fused_gpu`には、side 0もwalkする版、
count→scan→emit、slot 1（ほぼ全hitがqueue）、queue容量ちょうど/1組不足（作り直し）、side 0のspillしたrecordの
素数の各変種を追加し、--auditでCPU参照と比較する。queue境界のロジックはGPUの中だけにあるため、CPU CIでは
kernelのコンパイル（nvrtc_smoke）だけを確かめる。

## 測れなかったもの・限界

- ncu（DRAM bytes、achieved occupancy、warp stall）は権限がなく未計測（ERR_NVGPUCTRPERM、設定は変更していない）。
- 指標の分布はGNFS_PROFILEの短い区間（S3 220、16K 56タイル）。pipeline中のfallback回数は数えていない（profileの数え上げだけ）。
- 速度の数値はこの1台・このdriver・この領域のもの。fused無効の幅（2048など）や他の多項式は測っていない。
  side 0の枠1/32はRSA-129の2領域で決めた。gateを通る点が多い入力ではspillが増え得る（結果は正確）。
- 作業中に所有者の都合で中断があり、実行中だったGPUテスト（`gpu-time.csv`のtest-gpu-all、rc=3）は無効とし、
  全部やり直した（test-gpu-all-rerun）。ベンチマークは中断時に動いていなかった。
- GPU時間: `gpu-time.csv`の合計1,723秒（約28.7分。中断したテストの216秒、NVRTC compile、テスト、nsysを含む）。

## 再現

```bash
bazel build //:gnfs_native && executed/stage.sh final      # out/step5c/<dir> にexeをコピー
executed/ab.sh s3 final-s3 base final; executed/ab.sh k16 final-k16 base final
py -I validation/step5c/summarize_ab.py ab-summary.json ab-runs.csv out/step5c/abf/s3 out/step5c/abf/k16
executed/run1.sh out/step5c/exp/NAME out/step5c/final s3short 0 GNFS_PROFILE=1   # 同期プロファイル
py -I validation/step5c/export_experiments.py validation/step5c out/step5c/exp
executed/seg.sh s3 final-s3-0800 final 800 100 6 && py -I validation/step5-entry/analyze_nsys.py out/step5c/nsys/final-s3-0800.sqlite --depth 6
```

`seg.sh`は`out/step5c/ref/<region>`（baseの全タイルrun）を参照shardに使う。

| ファイル | 内容 |
|---|---|
| ab-runs.csv / ab-summary.json | master対7d502d7の交互A/B（S3・16K、追補） |
| ab-runs-cc0e8e4.csv / ab-summary-cc0e8e4.json | master対cc0e8e4の交互A/B |
| ab-summary-c5.json、dense-ab.json | 中間版c5のA/B、dense判定（試し割り対行合同式）のA/B |
| large-runs.json | `--all`のS3全1760タイル・16K全440タイル、chunkなしの2タイル、`--audit`の2タイル |
| nsys-dense-strip.json | dense判定とstripの除算のnsys集計 |
| ab-steps.json | 途中段階のA/B（base→new3、new4→new5）と単発のpipeline run |
| experiments.csv / experiments.json | GNFS_PROFILEの実験（変種・slot数・診断） |
| resieve-metrics.json | #15/#4の指標（hit分布、充填率、queue、CSR bytes、重複率、fallback） |
| nsys-*.json | nsysの集計（base/final × S3/16K） |
| executed/ | 実際に使ったスクリプトと診断変種のdiff |
| gpu-time.csv、manifest.json | GPU時間、来歴 |
