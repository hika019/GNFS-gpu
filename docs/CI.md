# CIの所要時間と短縮方針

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

- setup-bazelのdisk-cacheをworkflow単位で有効化する。既存のBazelisk/repository cacheも維持する。
- CI専用bazelrcで`build --build_python_zip=false`を指定し、runfiles/manifestで実行する。
  利用者の通常ビルドや配布形式は変更しない。
- feature branchのpushでは起動せず、pull_requestで検証する。masterへのpushと手動実行は維持する。
- 同じworkflow/event/PRまたはrefの古い実行はconcurrencyでキャンセルする。
- CPU16テスト、Windows NVRTC、両OSのCLI buildは全て維持する。required checkのjob名も変えない。

cacheが空の初回はコンパイルが必要で、restore/saveの時間もかかる。何分に短縮するかはGitHub runnerでの
cold/warm比較が必要であり、ローカル試験の秒数からは推定しない。
PRのcacheは通常PRのmerge refに保存されるため、masterでの初回cache準備が済む前には共有の利益を得にくい。

参照: [setup-bazel 0.15.0のcache仕様](https://github.com/bazel-contrib/setup-bazel/blob/0.15.0/README.md)。

## ローカル検証

CIのCPU16対象とnvrtc_smokeに`--build_python_zip=false --test_output=errors`を付けてWindowsで実行する。
CLIも同じflagでbuildし、既存のmsieve_e2eでCLI経由のrunfiles参照と外部実行ファイル呼出しを検証する。

Windowsで上記17テスト成功（5件cached）。Python test 12件を新規実行し、msieve_e2eも成功した。
ローカルBazel経過時間は101.045秒だが、既存action cacheが温まった環境なのでGitHub Actionsの短縮幅とは比較しない。
