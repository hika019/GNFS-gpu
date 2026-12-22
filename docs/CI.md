# CI と PR の検証記録

<a id="gpu-review"></a>

## GPU に影響する変更のレビュー（[#45](https://github.com/hika019/GNFS-gpu/issues/45)）

[CPU ワークフロー](../.github/workflows/cpu.yml) は Windows と Ubuntu で
CPU テスト、NVRTC によるコンパイル、CLI ビルドを行う。両ジョブが成功しても、
実機での GPU 試験の結果は別に確認する。

1. PR 作成者は [PR テンプレート](../.github/pull_request_template.md) に最新の
   head SHA と CPU CI の実行 URL を記入する。文書だけの変更などで GPU 試験を
   対象外とする場合は理由を示し、レビュアーが差分と照合する。実機がない場合は「未実施」とする。
2. 対象の PR では OS ごとに実機の情報と両欄の結果を記入する。ログには対象 SHA、
   実施日、入力と seed の識別情報、Issue に挙げた確認項目ごとの結果を残す。
   WSL2 の記録は別行に追加し、ホストとゲストを明記する。ネイティブ環境の結果と混同しない。
3. レビュアーは CPU CI が両方成功し、対象の全欄が「合格」で、同じ PR の head SHA に
   対応するログを確認できた場合に承認する。失敗は「失敗」、一部のみ実施・ログ欠落・
   SHA 不一致は「保留」とする。追加 push 後は前の判定を引き継がない。

これは手動の確認手順であり、GitHub の自動マージ制限は設定していない。

## CI の所要時間と短縮方針

2026-12-03 JSTにPR #60のGitHub Actionsログを調査した。
[PR実行](https://github.com/hika019/GNFS-gpu/actions/runs/47013091866)と
[push実行](https://github.com/hika019/GNFS-gpu/actions/runs/47013002317)は同じcommit `914985d`を重複検証していた。

## 調査結果

| PR実行の処理 | Windows | Ubuntu |
| --- | ---: | ---: |
| ジョブ全体 | 16分50秒 | 3分57秒 |
| CPU testコマンド（依存取得・解析・ビルド込み） | 15分16秒 | 3分42秒 |
| NVRTC testコマンド（ビルド込み） | 45秒 | 既存方針で対象外 |
| CLI buildコマンド | 25秒 | 3秒 |

CPU testコマンドのBazel内部集計はWindows 912.806秒・11,933 actions、Ubuntu 221.276秒・6,849 actions。
Windowsの各テスト本体は最長でもadvanced_cpuの43.7秒、msieve_e2eの33.6秒だった。
NVRTC本体は24.4秒であり、GPU向けdevice programのコンパイルが15分を使っているわけではない。
各処理は並行するため、個々のログ表示時間やテスト時間を足してwall内訳にはできない。

repository cacheはWindows約659MB、Ubuntu約549MBが復元されている。
一方でsetup-bazelのdisk-cacheはfalseで、コンパイルしたLLVM libc++/libc++abiやアプリ・テストの成果物を次runへ残していなかった。
WindowsのログにはPythonのbuild data生成（PowerShell）とzipapp梱包が長く現れている。
Bazel 8.5.0のrules_python 1.9.3はnativeの`--build_python_zip`を参照するため、
`--@rules_python//python/config_settings:build_python_zip=false`だけでは梱包を止められない。

## 修正

- Bazelのdisk cacheを有効化する。既存のBazelisk/repository cacheも維持する。
- CI専用bazelrcで`build --build_python_zip=false`を指定し、runfiles/manifestで実行する。
  利用者の通常ビルドや配布形式は変更しない。
- feature branchのpushでは起動せず、pull_requestで検証する。masterへのpushと手動実行は維持する。
- 同じworkflow/event/PRまたはrefの古い実行はconcurrencyでキャンセルする。
- CPU16テスト、Windows NVRTC、両OSのCLI buildは全て維持する。required checkのjob名も変えない。

cacheが空の初回はコンパイルが必要で、restore/saveの時間もかかる。何分に短縮するかはGitHub runnerでの
cold/warm比較が必要であり、ローカル試験の秒数からは推定しない。
PRのcacheは通常PRのmerge refに保存されるため、masterでの初回cache準備が済む前には共有の利益を得にくい。

参照: [setup-bazel 0.15.0のcache仕様](https://github.com/bazel-contrib/setup-bazel/blob/0.15.0/README.md)。

## ローカル検証（初期設定）

CIのCPU16対象とnvrtc_smokeに`--build_python_zip=false --test_output=errors`を付けてWindowsで実行する。
CLIも同じflagでbuildし、既存のmsieve_e2eでCLI経由のrunfiles参照と外部実行ファイル呼出しを検証する。

Windowsで上記17テスト成功（5件cached）。Python test 12件を新規実行し、msieve_e2eも成功した。
ローカルBazel経過時間は101.045秒だが、既存action cacheが温まった環境なのでGitHub Actionsの短縮幅とは比較しない。


## Actions上のcold/warm比較とNode.js 24移行

PR #61初回の[Windows job](https://github.com/hika019/GNFS-gpu/actions/runs/47016389176/job/143946791823)は17分58秒で、
CPU工程15分26秒、NVRTC 47秒、CLI build 71秒。disk cacheが空だったため全体短縮にはならなかった。
zip処理はログから消え、msieve_e2e本体は旧33.6秒から4.9秒になったが、依存ビルドが支配的だった。

同じcommitの[Windowsだけの再実行](https://github.com/hika019/GNFS-gpu/actions/runs/47016389176/job/143955761071)は成功し、
17分58秒→5分23秒（約70%減）になった。CPU工程は217秒、NVRTC 7秒、CLI build 63秒。
約34MBのdisk cacheを復元し、CPU工程は10,938 disk cache hits・969 internal actionsでlocal compileは0。
この比較は同一commit再実行なので、ソース変更後やcacheが空の実行にも同じ時間を保証する値ではない。
CLIの別invocationやBazelの解析・cache materializationには引き続き時間がかかる。

このrunでNode.js 20非推奨警告の対象はcheckout@v4とsetup-bazel@0.15.0だった。
checkout@v7.0.1、setup-bazel@0.19.2、actions/cache@v6.1.0のaction.ymlは全て`using: node24`。
GitHub hosted runnerの2.338.2はcheckoutのNode24最低要件2.327.1を満たす。

setup-bazelの新versionはcache keyにarchitectureを加えるため、内蔵disk-cacheの単純なversion更新では旧cacheを見つけられない。
ビルドcacheをactions/cacheへ移し、同じ実保存pathと旧key prefixをfallbackにして移行する。
新しいkeyはOS/architecture、Bazel/module hash、commit SHAを含み、次commitからはcompatible prefixで復元する。
従来のBUILD hashだけのimmutable keyと異なり、ソースだけ変えたcommitの出力も保存できる。
Bazelは復元した個々の出力を入力hashで検証する。新setup-bazel自身のBazelisk/repository cacheは新namespaceで初回準備になる。

## PR #61 の Windows 障害への対応（2026-12-03 JST）

[run 47020576915](https://github.com/hika019/GNFS-gpu/actions/runs/47020576915) はUbuntu成功、Windowsは16件中14件成功・2件失敗だった。
`msieve_smoke` と `msieve_e2e` が、runfiles内の `msieve.exe` / `gnfs.exe` を解決する時点で
`NotADirectoryError: [WinError 267]` になった。数学処理を始める前の実行ファイル参照の障害である。
旧namespaceのdisk cacheから10,913 actionsを復元していたが、cacheが原因かどうかはログだけでは確定できない。
ローカルのdirectory runfiles設定では両テストをcacheなしで実行して成功し、hosted runnerとの差が残る。

Windowsでは従来の `--build_python_zip=true` に戻し、Linuxのみ `false` を使う。
併せてdisk cacheを `gnfs-bazel-v2-` に分け、旧cacheのfallbackを外して、launcher形式の変更をcleanなcacheで検証する。
依存取得用cacheとNode.js 24対応Actionは維持する。初回は再コンパイルが必要。
上記の5分23秒は修正前の測定であり、修正後の時間の根拠にはしない。
