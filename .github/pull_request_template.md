## 変更概要
<!-- 何を・なぜ・どう変更したかを簡潔に記載してください -->

## 関連 Issue
<!-- 例: Closes #45 / Refs #45 -->

## 検証チェックリスト

### CPU CI（必須）
- [ ] CPU CI（`ubuntu-latest` / `windows-latest`、NVRTC スモーク `//:nvrtc_smoke`、`//:gpu_gate_unit` を含む）がグリーンである

### GPU 差分検証ゲート（GPU / シーブ / コファクタ / メモリプール / レスキュー / LA 変更時は必須）
> **重要**: 未実行（`NOT_RUN`）やスキップ（`SKIPPED`）は **PASS として扱いません**。
> 対象変更を含む PR では `bazel run //:gpu_gate -- --output-dir out/gpu-gate` を実行し、`python3 tools/gpu_gate.py --validate-report out/gpu-gate/gpu_gate_report.json` が終了コード 0 で通った結果（`gpu_gate_summary.md`）を以下に貼り付けてください。

- [ ] `gpu_gate_report.json` が `--validate-report` で検証通過（`Overall Verdict: PASS`）
- [ ] 変更対象が GPU / シーブ / コファクタ / メモリ / シャード / LA に非該当であることを確認済み（該当する場合は上段をチェックし、結果表を必ず添付すること）

### 実行プロベナンス & 6 ゲート結果（`gpu_gate_summary.md` を貼り付け）
<!--
以下を `out/gpu-gate/gpu_gate_summary.md` の出力で置き換えてください:
- Commit SHA: `<40-hex>`
- OS / GPU / NVIDIA Driver / CUDA Version (13+)
- gnfs_native / gnfs_cpu SHA-256
- 6 ゲート結果表: exact_audit / operational_profile / dedup_order / oom_budget / resume / la_kernel
-->
