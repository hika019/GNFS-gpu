# GNFSふるい後処理：GPU向け設計とLean証明

## 対象と成果

ふるいの候補bitmapから、両側の整数ノルムの因数分解を確認するまでを扱います。
GPU向けには「候補compact → 厳密ノルム → resieve/試し割り → 残余分類 → rho/ECM → 証明書検証」を提案します。
残余のビット幅と処理段階ごとにキューを分け、短いカーネルを繰り返す構成です。

Postprocess.leanには実行可能な参照関数と一般定理を収録しました。
Pipeline.leanは前回のふるいスコア保存と今回の両側候補抽出を接続します。
Lean 4.19.0 + Stdで検証済み。CUDAカーネル、GPU計測、ECM実装は含みません。

GNFSの「関係式」は整数ノルムの積一致だけでは完結しません。
代数側の素イデアル識別、符号、例外素数等は別途必要です。
今回のverifyRelation_soundは、原始的な(a,b)と両側の整数ノルム因数分解証明書の健全性を保証します。
完全なGNFSの関係式・行列・平方根工程の正しさを保証する定理ではありません。

## 1. 両側の候補をcompactする

位置xについて有理側・代数側の条件を

    keep[x] = (S0[x] >= T0[x]) AND (S1[x] >= T1[x])

とします。閾値は位置依存でも構いません。
GPUではbitmap AND、popcount、exclusive prefix scan、scatterで候補を連続配列へ詰めます。

    rank[x] = sum_{y<x} keep[y]
    if keep[x]: candidates[rank[x]] = candidate(x)

候補生成の順序が不要ならblock単位の予約も候補ですが、安定compactの参照仕様を基準にします。

LeanのpackFromはこのprefix rankとscatterをリストで表現します。

* pack_values: 出力の値列は元の列をkeepでfilterしたものと同じ。
* pack_indices: 出力添字はoffsetから連続するrangeである。
* pack_no_collisions: 出力添字に重複がない。
* both_sides_exact: 一方をfilterしてから他方をfilterしてもANDと同じ。
* sieve_to_compact_exact: 前回のsortedBucketによるふるいから得る候補は逐次スコアから得る候補と同じ。

この証明はGPUのscan実装やbarrierを検証したものではありません。
入力に同じ候補が複数あれば、compactはその多重度を保存します。重複除去とは別です。

## 2. ノルムを厳密に計算する

各候補について

    N0 = abs(F0(a,b)), N1 = abs(F1(a,b))

を整数で評価します。ふるい中の近似logノルムを因数分解の入力に流用しません。
原始性gcd(abs(a),abs(b))=1も最終確認します。
簡易なgcd(i,j)チェックだけでこの条件が確認済みとはしません。

GPU配置案:

* 候補ごとに固定幅の多倍長整数を持つ。
* normの幅とcofactorの幅を別に見積もる。
* 例えば64/96/128-bit等の残余キューへ分ける。これは例であり、全GPUでの最適値ではない。
* limb配列は同じlimb番号の隣接候補を連続配置するSoAを候補とする。
* 少数limbなら1 thread/candidate、多limbなら複数lane/candidateを比較する。
* multiply-addのcarry、最大ノルム、オーバーフロー時のfallbackを設計する。

Leanの最終検証器はnorm0/norm1をInt→Int→Intの正確な評価関数として受け取ります。
多項式の評価カーネル・固定幅整数への精密化は未証明です。
ゼロノルムはverifySideで拒否します。負のノルムは絶対値で因数分解し、実運用では符号も別に保持します。

## 3. resieveで試し割り候補を減らす

全候補×全因子基底の総当たりは、通常は無駄が大きくなります。
候補bitmapに対してふるいを再走査し、ヒットした(candidateID, factorBaseID)だけを生成する案です。
元のbucketにIDがない場合、位置とlog重みだけから素数を逆算してはいけません。

    candidateIDでsort/group
    CSR offsets + factorBaseIDs
    候補ごとに関連する素数だけを試し割り

同じ素数の複数root/prime-powerイベントは、試し割り処理では一度まとめて指数を数えます。
一方、代数側の素イデアルIDの情報は、整数素数の重複除去で破棄してはいけません。

resieve候補の完全性は今回未証明です。取り逃した小素数は残余に残ります。
最終の積検証は誤った採用を防げますが、取り逃しによる処理量増加や候補棄却による収率低下を回復しません。

## 4. 試し割りは指数と残余を保持する

各pについて

    while n > 0 and n % p == 0:
        n = n / p
        exponent[p] += 1

とし、元ノルムと常に

    N = product(p^exponent[p]) * residual

の関係を保ちます。

Leanではstrip fuel p nが指数・残余を返します。
strip_productは任意のfuelで積を保存することを証明します。
strip_completeはp>1、n>0、fuel>=nのもとで残余が正かつpで割れないことを証明します。
fuel=nは形式化上の十分条件です。実際は割れなくなれば即停止し、p>=2では反復数は対数的です。
trialDivisionは複数pを処理して(p,exponent)列と最終残余を返します。
trial_productが全体の積保存を保証します。

例:

    N = 2520
    base primes = [2,3,5]
    result = [(2,3),(3,2),(5,1)], residual=7
    2520 = 2^3 * 3^2 * 5 * 7

special-qは通常のbaseの外でも既知の因子です。
実装では既知因子台帳に一度だけ記録し、後の積確認で復元します。
スコア調整・事前除算・試し割りの二重計上を避けます。
同梱の最終検証器でqをsmall側へ含めるなら、検証対象baseにもその既知素数を明示的に含めます。

## 5. 残余を分類し、処理時間の近い仕事をまとめる

Lを残余素因子1個の上限、kを許容する残余素因子の個数とします。
この成果物では個数は多重度込みです。11^2は2個と数えます。
実装固有のdistinct-prime規約と混同しないでください。

| 残余C | 処理 |
|---|---|
| C=1 | この側の分解完了 |
| Cが素数、C<=L、k>=1 | 残余因子1個として完了 |
| Cが素数、C>L | この方針では棄却 |
| C>L^k | この方針では棄却可能。Leanで証明 |
| その他の合成数 | rho/ECM等へ投入 |
| 因子探索の予算を使い切った | 未解決。再試行/fallback、または収率低下を許容して破棄 |

「未解決」は数学的に不適格であることの証明ではありません。
またC<=L^kだけでは採用できません。各素因子の上限・個数を個別に確認します。
LやL^kを機械整数で計算するときもオーバーフロー対策が必要です。

mfbは合成残余の処理幅/上限、lpbは個々の残余素因子の上限に対応する別の設定です。
実装上のmfb制限による棄却が、常にL,kによる数学的棄却と一致するわけではありません。

GPUのキューキー例:

    (side, limbCount, algorithmStage, effortLevel)

単一カーネル内で候補ごとに長さの違うwhileループを最後まで実行すると、長い候補にwarpが引きずられます。
一定量の仕事を行ったら状態を書き戻し、完了/再試行/別幅のキューへcompactする案です。
ECMでは(cofactor, curve)の独立仕事も並列化できますが、同じcofactorへの成功結果はIDで整合を取ります。
ふるいと後処理のstream overlapは帯域・レジスタ・VRAMの競合を実測して採用します。

Leanのtwo_queues_preserveは二分分類で要素と多重度が保存されることを、queue_filter_permは並べ替え後も同じ検証で同じ採用多重集合となることを証明します。
これは実装のキュー容量、atomic、複数curveの完了競合の証明ではありません。

## 6. 因子探索器の出力を検証する

rho/ECMの出力候補dは、必ず

    1 < d < C
    C % d == 0

を確認し、(d,C/d)へ分解します。
両方がさらに合成数なら再投入します。

checkedSplit_soundは、受理した分割がC=a*b、1<a<C、1<b<Cを満たすことを証明します。
split_preserves_productは、未処理因子リスト中のCをa,bへ置換してもリスト全体の積が変わらないことを証明します。
これはECMの曲線公式やMontgomery乗算の証明ではありません。
誤ったdを最終結果として採用しないための、独立した境界検証です。

## 7. 最終証明書を検証する

各側の証明書はsmall factorsとresidual factorsを多重度込みで持ちます。
検証条件は次のとおりです。

1. ノルムの絶対値Nが正。
2. product(small)*product(residual)=N。
3. small各項が素数で、指定baseに属する。
4. residual各項が素数で、各項<=L。
5. residualの項数<=k。

verifyResidual_exact / verifySide_exactは、実行可能なBool検証器とこれらの数学的条件が同値であることを証明します。
verifyRelation_soundはさらにgcd(abs(a),abs(b))=1と両側の検証をまとめます。

ここではresidual側の因子がbaseに属さないことは要求しません。
base因子が残っていても整数分解の正しさは壊れませんが、残余因子の個数を余分に使い、通常の完全な試し割りより採用条件が保守的になり得ます。

**primeCheckは定義から証明するための低速な厳密参照判定です。実用GPU向けの素数判定ではありません。**
2以上p未満の全除数候補を調べます。33-bitの素数等にそのまま実行しないでください。
実装では対象範囲で正当性が確立した決定的判定、または検証可能な素数証明書へ置換します。
高速判定器への置換の証明は未実施です。probable-prime合格だけをこの定理のPrimeSpecへ読み替えることはできません。

## 8. 後続のrelation filteringとの境界

実際の出力レコードは(a,b)、両側の符号、素数指数、代数側の素イデアルIDを持つ必要があります。
その後には重複除去、singleton除去、merge、GF(2)疎行列構築などがあります。

GPU候補は、正規化した関係式キーのsort/unique、ideal IDごとのsort/reduce、degree更新です。
ただしsingleton除去は反復処理であり、削除後の次数を正しく更新する必要があります。
また「各整数ノルムが平方になる」だけで代数的平方根条件がすべて解決するわけではありません。
この部分のアルゴリズム詳細・形式証明・線形代数・平方根工程は今回の追加範囲には含めません。

## 9. 形式証明の対応表

| ファイル/定理 | 内容 |
|---|---|
| Postprocess / pack_values, pack_indices, pack_no_collisions | stable compactの値・連続添字・衝突なし |
| Postprocess / both_sides_exact | 両側filterとANDの同値性 |
| Postprocess / two_queues_preserve, queue_filter_perm | 分類・並べ替えと多重度保存 |
| Postprocess / strip_product, strip_complete | 試し割りの積保存・十分なfuelで割り切る |
| Postprocess / trial_product | 複数因子の除去後もノルムを復元可能 |
| Postprocess / checkedSplit_sound, split_preserves_product | 正しい非自明分割と未処理因子の積保存 |
| Postprocess / primeCheck_exact | 低速な厳密素数判定の仕様との同値性 |
| Postprocess / verifyResidual_exact | 素数・上限・個数・積の検証 |
| Postprocess / residual_bound, reject_too_large | L^kによる安全な早期棄却 |
| Postprocess / accepted_side_product, verifySide_exact | 試し割り結果と残余因子の接続、片側証明書 |
| Postprocess / verifyRelation_sound | 原始性と両側の整数ノルム証明書 |
| Pipeline / sieve_to_compact_exact | 前回のふるい証明と候補compactの接続 |

未証明: CUDA実装・scanカーネル・固定幅多倍長演算・ノルム評価・resieve完全性・ECM/rho本体・高速素数判定・素イデアル復元・後続filtering・速度。
正しさの証明から高速化率は導けません。
測るべき指標は候補数/秒だけでなく、検証済み関係式/秒、同一special-q範囲での収率、CPU時間、VRAM、転送量です。

## 10. 再検証

Lean 4.19.0とPython 3がPATH上にある環境で:

    python3 verify.py

単体の証明だけなら:

    lean Postprocess.lean

依存するファイルを手動で確認する場合:

    lean -o GNFS.olean GNFS.lean
    lean -o Postprocess.olean Postprocess.lean
    LEAN_PATH=. lean Pipeline.lean

verify.pyは3ファイルを順に検証し、終了コードとsorryAxの不在を確認します。
各主要定理の#print axiomsも出力します。標準公理propext / Quot.sound / Classical.choiceは使用されます。
独自axiom、sorry、admit、native_decideは使用していません。

## 11. 一次資料

* Andrea Miele, Joppe W. Bos, Thorsten Kleinjung, Arjen K. Lenstra,
  Cofactorization on Graphics Processing Units, CHES 2014.
  https://graphsearch.epfl.ch/en/publication/1e5d81ba-4f20-49b3-9b17-7a7477346fa8
  NFS後処理のGPU化についての論文。今回閲覧できたのは機関公開の抄録です。
* Joppe W. Bos, Thorsten Kleinjung, ECM at Work.
  https://www.joppebos.com/ecmatwork.html
  著者によるGPU向けECM演算・メモリの説明。
* kyleaskine/cuda-sieve, bench/STATUS.md.
  https://github.com/kyleaskine/cuda-sieve/blob/main/bench/STATUS.md
  bitmap交差、compact、試し割り、cofactorキュー、幅ごとの処理の実装例。
  開発者の記述であり、今回独立した性能・完全性の監査はしていません。

閲覧・検証日: 2026-11-29 (日本時間)。
