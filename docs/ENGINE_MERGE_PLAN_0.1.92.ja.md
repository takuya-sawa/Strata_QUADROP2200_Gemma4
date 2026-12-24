# エンジン統合の計画: v0.1.69 (0.2.22) → v0.1.92 (0.2.40)

Status: **on-hold** (2026-12-24)。Muse-Glimmer の統合 (別タスク) は完了済みで、
`strata-glimmer` は [src/glimmer](../src/glimmer) として OPT-IN ビルドで動きます
([UPSTREAM_ENGINE_v0.1.92.ja.md](UPSTREAM_ENGINE_v0.1.92.ja.md))。
ただし P2200 (0.17 tok/s) と RTX 3070 の実機確認で Glimmer が実用レベルに
ならなかったため、Gemma 4 継続の判断。このドキュメントは**ルートエンジン本体**
(`strata`, `strata-gemma4` など) を本家 0.1.92 まで更新する際の作業計画であり、
必要になってから実行する。

## 現状の差分 (2026-12-23 計測)

- 本家 `upstream/main` = `715c2c3b1` (Strata 0.2.40 / engine 0.1.92)。フォークの
  エンジン時点 `b28ca95e` (v0.2.22 / 0.1.69) からは **4,094 コミット**。
- フォークと本家の共通 ancestor は**ない** (フォークは独自 Initial import から)。
  よって git merge は不可で、前回 (v0.2.22) と同じ「三_way マージ」方式になる。
- 共有ディレクトリ (src/kernels, core, artifact, spec, ngram, quant, prefill, tp,
  plan, program, split, image, platform と include/) のみで数えると:
  **変更 174 / 追加 132 / 削除 17 ファイル、約 +116k / -10k 行**。
- 削除 17 はすべて `src/prefill/` の MMQ/MoE 系統 (`moe_mmq*`, `moe_ws*`,
  `mmq_*`, `ggml_cuda_host.cu`)。本家側が retire したファイルで、フォークの
  `strata` エンジンが参照しているか要確認 (gemma4 の GPU オフロードは
  ggml-CUDA 経由なので、直接参照は無さそう。要 grep 検証)。

## フォーク固有で保持すべきもの (マージ時の conflict 解决方針)

| 項目 | 内容 | 方針 |
| --- | --- | --- |
| `src/gemma4/` + `strata-gemma4` ターゲット | Gemma 4 26B-A4B サーバー (本家 engine 0.1.92 には存在しない) | **保持**。本家 0.1.92 の engine/CMakeLists.txt には対応するエントリがないため、フォーク側の `cmake/strata_gpu_engine.cmake` の記述をそのまま残す |
| `src/dsv41/` のフォーク調整 | `cmake/strata_gpu_engine.cmake` 内の dsv41 ターゲット定義 (tools/ レイアウト書き換え含む) | 本家 0.1.92 にも dsv41 があるがレイアウトが違う (`engine/src/dsv41` 新形式)。片方を採用する判断が必要 |
| `tools/` レイアウト | 本家は `../terminal/tools` 前提のパスをフォークは `tools/` に書き換え済み | フォーク側を維持 |
| README 8 言語 | フォーク専用ページに差し替え済み | 本家の変更を取り込まない |
| `build-local-p2200/` のビルド設定 | CUDA 12.2 + gcc-12 + sm_61 + STRATA_EXPERIMENTAL_SM60 | 維持。nvcc 12.2 は gcc 13 非対応の点に注意 |

## 推奨手順 (前回の v0.2.22 統合を踏襲)

1. **ベースライン確保**: 現状の `build-local-p2200/strata` + `strata-gemma4` の
   速度与を docs/P2200_GEMMA4.md の手順で再測定 (回帰判定の基準)。
2. **三_way マージ**: common base は `b28ca95e` (v0.2.22 engine)。
   - `git merge-file` または `git read-tree` で base=0.2.22 / ours=フォーク /
     theirs=upstream/main の engine サブツリーをマージ。
   - 削除 17 ファイル (prefill MMQ 系統) は本家側の削除を採用し、フォーク側
     参照 (`grep -rn "moe_mmq\|mmq_" src/ cmake/`) がゼロであることを確認。
   - conflict は「フォーク固有 = 保持、本家更新 = 採用」が原則。
3. **ビルド検証**: `cmake -B build-merge-test -DSTRATA_ENABLE_CUDA=ON
   -DCMAKE_CUDA_ARCHITECTURES=61 -DSTRATA_EXPERIMENTAL_SM60=ON` + gcc-12 で
   `strata`, `strata-gemma4`, `strata-glimmer` の 3 ターゲットがコンパイル通过。
4. **実機検証**: Gemma 4 Q4_0 の速度与をステップ 1 と比較 (prefill/decode/KV 再利用)。
   劣化があれば該当コミットを特定して差し戻す。
5. **ドキュメント更新**: docs/P2200_GEMMA4.md のエンジン版を 0.1.92 に更新、
   この計画ドキュメントを retire。

## リスク

- 差分が 10 万行級で、conflict 解决に considerableな時間がかかる。
- 本家 0.1.92 の一部経路は CUDA 13 / 新しめ GPU 前提の可能性があり、sm_61 での
  コンパイル・実行はファイルごとに確認が必要 (特に `STRATA_EXPERIMENTAL_SM60`
  経路と ggml 依存部分)。
- Gemma 4 の KV キャッシュ永続化 (c157dc1) などフォークの直近機能は本家に対応
  実装がないため、マージ後もフォーク側コードを残す。