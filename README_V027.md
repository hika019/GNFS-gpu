# GNFS CUDA v0.2.7 — NVRTC / Driver API (experimental)

Windows x64、Linux x64 / ARM64を対象にしたMSVCコンパイラ不要の構成です。Bazelisk/Bazel 8.5.0 と対応する NVIDIA Driver を用意してください。初回は外部依存のダウンロードにネット接続が必要です。WindowsのNVIDIA配布DLL自体がVisual C++ Redistributableを要求する可能性はありますが、Visual Studio Build ToolsやWindows SDKの手動導入を前提にしていません。

## ビルド / テスト（OS共通）

```
bazel build //:gnfs
bazel test //:unit //:cpu_e2e --test_output=all
bazel test //:nvrtc_smoke --test_output=all
bazel test //:gpu_e2e --test_output=all
bazel run //:gnfs -- 100160063 --B 100 --lp 300 --audit
```

旧config `ada`, `blackwell`, `dgx-spark` は互換用です。GPUアーキテクチャは起動時にデバイス0から検出します。Bazelによるネイティブビルドを対象とし、クロスコンパイル用設定ではありません。

## v0.2.7 修正

- Windowsユーザー実機でv0.2.6のGPUバイナリがビルド成功し、NVRTCコンパイルまで到達したが `nvrtc-builtins64_130.dll` のロードで失敗。
- NVRTC本体と同一ディレクトリのbuiltinsを絶対パスで明示的にロードし、NVRTCプログラム破棄まで保持する。システムのPATH変更・CUDA Toolkitの手動導入は不要。
- Bazelリポジトリ生成時にbuiltinsの実在を検証し、同一ディレクトリのDLL一式をrunfilesへ含める。
- `//:nvrtc_smoke` は実際のGNFSデバイスソースをsm_89向けCUBINにコンパイルしELFマジックを検査する。GPUカーネル起動やCUDAコンテキスト生成は行わない。NVRTC自身のドライバキャッシュ初期化を避けるためCUDA_CACHE_DISABLE=1を設定する。GPUテストは別途必要。
- v0.2.7のWindows DLLロード、Bazel、実NVRTCおよびGPUテストは未検証。Linux直接コンパイルの回帰検証はTEST_RESULTS.txt参照。

## v0.2.6 修正

- NVRTCアーカイブの実ファイルを確認してからWindows (`bin/x64`, `bin`, `lib/x64`, `lib`) / Linux (`lib`, `lib64`) に対応するruntime filegroupを生成。異なるOS用の空globを評価しません。同じディレクトリのDLL/SOを同梱します。
- 実行時のrunfilesディレクトリ探索にも `bin/x64`, `lib/x64` を追加。
- Windowsでv0.2.5のBazel CPU単体・E2Eが成功したユーザー報告に合わせ、platforms 1.1.0 / rules_cc 0.2.25 に直接依存バージョンを更新。
- 旧版から上書きする場合、`.bazelrc`、`MODULE.bazel`、`BUILD.bazel`も更新してください。rules_cuda は不要です。v0.2.6のBazel/NVRTC/GPU実行は未検証です。

## 変更点

- Bzlmodに hermetic-llvm 0.8.22 を登録。WindowsのGNU ABI/MinGW、LinuxのGNU ABIを利用する設計。OS側のMSVC/GCC検出への依存を解消することを意図しています。
- rules_cuda、nvcc、CUDART、CUBへのビルド依存を除去。NVRTC 13.0.88（CUDA Toolkit 13.0.2）をNVIDIA公式配布元からOS/CPU別にSHA256検証付きで取得。Bazel runfiles経由でDLL/SOを動的ロードします。
- CUDA Driver APIで起動時にGPUカーネルをCUBINへコンパイルし、同一プロセス内で再利用します。ディスクキャッシュは未実装。必要ならGNFS_NVRTC環境変数にNVRTCライブラリの絶対パスを指定できます。
- GPU上のイベント生成・compact・cofactorizationは維持。CUBのscan/sort/reduceをHillis–Steele scan、bitonic sort、同一キーの区間集約に置換。性能面ではCUBより遅くなる可能性が高く、最適化は未実施です。
- `src/device_source.hpp` は `tools/generate_device.py` が `core.hpp` と `gpu_legacy.cu` から生成。変更後は再生成してください。`gpu_legacy.cu` は旧実装参照兼カーネルの原本であり、ビルド対象外です。
- Leanの証明は維持。新規scan/sort/Driver APIコードの形式証明は未実施。従来の64-bit GPUノルム等の制約は維持しています。

## 検証範囲

Linux上でGCC直接コンパイルによるCPU単体・E2E、GPUホスト側C++のコンパイル/リンク、GPUホストバイナリのCPUモードE2E、GPU scan/sort/reduceのCPU逐次模擬を実施。Bazel、Windows、NVRTCによるデバイスコードコンパイル、実GPUの動作・性能は未検証です。Bazelは検証環境から取得できませんでした。詳細はTEST_RESULTS.txtを参照。完全なHermetic Buildが実機で成立したことを保証する版ではありません。

旧版のアルゴリズム・パラメータ解説は ALGORITHM_LEGACY.md を参照（旧Bazel設定・ビルド手順は適用しないこと）。

## 参照

- https://registry.bazel.build/modules/llvm/0.8.22/
- https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.0.2.json
- https://docs.nvidia.com/cuda/archive/13.0.2/nvrtc/index.html
