# GNFSのGPU向けふるい：合同式 → イベント列 → タイル別加算

## 追加: ふるい後処理 (2026-11-29)

今回の追加設計は **POSTPROCESS.md** を参照してください。
Postprocess.leanに候補compact・試し割り・残余分類・因数分解証明書の検証を、
Pipeline.leanに前回のふるいから候補compactまでの接続を追加しました。

全証明の再検証は `python3 verify.py` で行えます。
下記の本文は前回のふるい設計です。「未証明」の記述は、今回の後処理を含めて
GNFS全体やCUDA実装が証明済みという意味にはなりません。

## 結論

推奨する表現は **疎な位置–重みイベントの集約** です。
小さい素数はタイル内で直接加点し、中・大の素数はヒット位置をイベントにして、タイル別に配り、同じ位置を並列リダクションします。
これは既存の line / lattice / bucket sieve を組み合わせた設計です。新発明や、CPUより速いという実測結果を主張するものではありません。

同梱の GNFS.lean は Lean 4.19.0 + Std で実際に検証済みです。
`lean GNFS.lean` で再検証できます。Mathlibは不要です。

## 1. GNFSとの対応

有理側・代数側の同次多項式を F_s(a,b) とし、片側ずつ処理します。
通常のアフィン因子基底要素 (p,r) は f_s(r)=0 mod p を満たし、

    a - r*b = 0 mod p

となる格子点に重み w_p ≈ C*log(p) を加えます。
F_s(a,b)=b^d f_s(a/b) という説明は b が可逆な場合に直接成立します。
根から割り切れるという向きは同次化で扱えますが、因子基底全体の完全性には射影根なども必要です。

special-q の基底を (a0,b0), (a1,b1) とすると、

    a=a0*i+a1*j, b=b0*i+b1*j
    A=a0-r*b0, B=a1-r*b1
    a-r*b = A*i+B*j

です。この整数恒等式と割り切れ条件の同値性をLeanで証明しました。

Aがpを法として可逆なら、u*A=1+p*vを満たす逆元証明書(u,v)を使って

    p | A*i+B*j  <=>  i mod p = (-u*B*j) mod p

に変形できます。これもLeanで証明済みです。
逆元生成器そのものは証明せず、出力のBezout恒等式を前提にします。

行の左端を L、幅を W、x=i-L とすると、

    rho_j = (-u*B*j-L) mod p,  0 <= rho_j < p
    x = rho_j + k*p,  0 <= x < W

を列挙すれば、その行のヒットが得られます。
実装上は各行のrhoを個別に計算しても、行間でrhoを加算更新してもよいですが、後者のカーネル実装はこの成果物に含みません。

例: p=7, rho=3, W=25 なら [3,10,17,24]。

### 例外を落とさないために

* pが素数でA=0 mod pなら、B*j=0 mod pの行全体がヒットし、それ以外は空です。
  `degenerate_row` はA=p*kの場合に条件がB*jへ落ちることを証明します。
* pがspecial-qを割る場合など、A,B両方が0になる可能性を「起きない」としてはいけません。
* 射影根は一般の線形条件 alpha*a+beta*b=0 mod m として別エントリにします。
* 素数冪mではAが非可逆でも非零になり得ます。d=gcd(A,m)についてd|B*jを判定し、
  成立時はdで割った合同式を解くか、厳密な参照判定へフォールバックします。
  このgcd一般化・射影根生成・Hensel liftingは未形式化です。
* 素数冪を扱う場合、各p^kヒットへの増分をlog(p)とする等、重複加点の規約を固定します。
  無条件に各段階へlog(p^k)を足すと重複分を過大評価します。
* special-q分のノルムを先に割る方式と、スコアに加える方式を混在させてはいけません。

## 2. GPUでのデータ表現

因子基底項目fと位置xのヒットをH[x,f]∈{0,1}とすれば、

    S[x] = sum_f H[x,f] * w[f]

という整数の疎行列–ベクトル積として見られます。
ただし密行列Hを作ってGEMMする設計ではありません。ヒットだけを

    (position, weight)  // 必要ならfactor-base IDも保持

として記録します。同一positionの別因子からのイベントを消してはいけません。
同じ因子の誤った重複列挙も禁止です。証明はリストの多重度を保存します。

GPU処理案:

1. special-q・側・因子基底・行の組をまとめて並列に処理し、ヒット数を数える。
2. prefix-scanで各生成タスクの出力領域を確保する。
3. ヒットをSoA等の配列へ連続出力する。
4. position/Tでタイルを分ける。radix partitionまたはhistogram+scan+scatterを使用する。
5. タイル内でposition順に並べ、同じpositionの重みをsegmented reduceする。
6. 小素数の直接スコアを加え、ノルム由来の閾値と比較する。
7. 両側で生き残る候補をcompactし、厳密な試し割り・cofactorizationへ送る。

第1・3段階で通常行を列挙する参照アルゴリズム:

    rho = canonical_mod(-u*B*j-L, p)
    count = 0 if rho >= W else 1 + (W-1-rho)//p
    parallel for k in [0,count):
        x = rho + k*p
        emit(position=row*W+x, weight=w)

Lean内の実行可能なrowHitsは W//p+1 個の候補から範囲外をfilterします。
rho<pなら不要候補は高々1個なので、ヒット密度に沿う同じ列挙です。
上の厳密count式、prefix-scan、配列への出力、radix sortのCUDAコードを証明したわけではありません。

集約の参照アルゴリズム:

    for each tile in parallel:
        E = events belonging to tile
        sort E by position
        for each equal-position segment in parallel:
            score[position] += tree_sum(segment.weights)

これなら各位置への最終書き込みを1主体にできます。
ソートが重い場合は、タイル内のshared-memory atomicAddと比較します。
atomicを使えば無条件に高速、あるいはソートすれば競合コストがなくなる、という主張はしません。
整数加算の順序は変更できますが、重複更新の欠落・オーバーフローは許されません。

## 3. なぜ大小で分けるか

| 範囲 | 処理候補 | 理由 |
|---|---|---|
| ごく小さいp | 周期表、タイル内の点担当gather | イベントにすると密すぎる。規則性を使える |
| 中程度p | 行ごとの等差数列、warp/blockによる局所加点 | 1行に複数ヒットがあり列挙のセットアップを回収しやすい |
| 大きいp | 2次元格子walkerによる列挙とバケット | ヒットのない行をすべて走査する無駄を避ける |

証明した行方式を全因子基底に使うと、F個の項目・J行・総ヒットHに対して
概ね O(F*J+H) の列挙コストがかかります。
pが行幅Wよりはるかに大きいと、F*Jが支配的になり得ます。
したがって「等差数列化しただけで大規模GNFSに最適」とは言えません。
大素数用Franke–Kleinjung型walkerへの置換は有力ですが、その列挙器は今回未証明です。
置換時はイベント多重集合の同値性を別途証明し、今回の集約定理を再利用できます。

重み・位置を含むイベントが例えば8バイトなら、Hイベントを一巡読むだけで8Hバイトです。
出力、partition、sortの複数パス、再読み出しの実際の通信量はさらに増えます。
タイル単位・special-q単位でストリーミングし、全部を一度にVRAMへ展開しない設計が必要です。
rowHitsのLeanリストは数学的参照モデルであり、GPU上のリスト実行を勧めるものではありません。

Tensor Coreの密行列演算にするより、整数演算・scan・partition・局所集約を使う設計が自然だというのが今回の判断です。
閾値、タイルサイズ、atomic対sortの分岐点はGPUと入力次第で実測してください。

## 4. 何を形式証明したか

| Lean定理 | 内容 |
|---|---|
| lattice_pullback / lattice_hit_iff | special-q座標への線形条件の引き戻し |
| linear_row_iff / linear_row_residue | 逆元証明書を使った行の剰余条件への変換 |
| degenerate_row | Aがpの倍数の場合の条件簡約 |
| progression_exact / progression_unique | 剰余条件と等差数列の同値性・添字一意性 |
| rowHits_exact / rowHits_nodup | 有限領域の実行可能な列挙器が漏れ・重複なし |
| row_score_exact | その列挙器の加点が合同条件の指示関数と一致 |
| score_append | 分割して計算したスコアの加算で元に戻る |
| score_perm | イベントの順序変更でスコア不変 |
| bucket_exact | 自分のタイルだけを処理してもスコア不変 |
| sortedBucket_exact | 実際のList.mergeSortを用いてもスコア不変 |
| reduction_exact | 任意の二分加算木と逐次スコアが一致 |
| gpu_score_exact | 正しい多重度を持つバケットの加算木が元のスコアと一致 |
| gpu_threshold_exact | 同じ整数閾値に対して候補判定も一致 |
| score_le_budget / accumulator_bound | 自然数スコアの保守的な上限 |

中心定理のhは「加算木の葉が対象バケットのイベントの並べ替えである」という条件です。
GPUカーネルがこのhを満たすことは別の検証義務です。
この条件を、GPU実装全体が証明済みという意味に読み替えてはいけません。
一方、sortedBucket_exactとrow_score_exactは、ファイル内の具体的な参照関数について証明しています。

## 5. 証明していないもの

* 多項式根の生成と因子基底全体の完全性、special-q基底の生成・縮約・領域網羅性。
* 一般の射影根、分岐素数、非可逆な素数冪に対する完全なGNFS前処理。
* 浮動小数点ログ、固定小数点への丸め誤差、ノルムの近似と閾値調整。
* スコア閾値が「平滑であること」と同値という性質。通常の対数ふるいは候補抽出です。
* CUDAのメモリモデル、barrier、atomic、scan、出力領域、bucket overflow、race freedom。
* NatとUInt32等の機械整数の精密化。上限定理はそのための十分条件を与えるだけです。
* GPUでの高速化率、CPUとの優劣、実際のCUDAカーネル。

Natural number scoreを使うので数学上の加算はオーバーフローしません。
機械実装では中間値を含めた上限を保証する必要があります。
減算型のbyte score・飽和演算を使う実装と、自動的に同値だとは主張しません。

## 6. 検証と再現

ファイル:

* GNFS.lean: 証明と小さな実行例。
* lean-toolchain: leanprover/lean4:v4.19.0。
* verification.txt: 実際のLean実行結果と公理依存。

Lean/elan導入済みなら、このディレクトリで実行:

    lean --version
    lean GNFS.lean

終了コード0を確認済みです。sorry、admit、独自axiom、native_decideは使っていません。
公理依存に現れるpropext・Quot.sound・Classical.choiceはLeanの標準基盤です。
sorryAxへの依存はありません。実行例の#guardは一般定理の代替ではありません。

## 7. 一次資料

1. Jens Franke, Thorsten Kleinjung, Continued Fractions and Lattice Sieving.
   https://www.hyperelliptic.org/tanja/SHARCS/talks/FrankeKleinjung.pdf
   special-q格子、行ふるい、大素数の格子列挙、分割の基礎。
2. pstach/gls, GPU Lattice Siever.
   https://github.com/pstach/gls
   OpenCLによる実験。README自身がメモリアクセスとCPU処理の制約を記述。
3. kyleaskine/cuda-sieve.
   https://github.com/kyleaskine/cuda-sieve
   https://github.com/kyleaskine/cuda-sieve/blob/main/bench/STATUS.md
   special-q、small-prime、bucket、compact、cofactorizationのCUDA実装例。
   開発者の説明を参照したもので、性能や正しさを独立監査したものではありません。
4. NVIDIA CUDA Programming Guide.
   https://docs.nvidia.com/cuda/cuda-programming-guide/index.html

資料閲覧日: 2026-11-29 (日本時間)。引用先リポジトリは変化します。
Lean証明の検証には、これらの外部リポジトリは不要です。
