# 本家エンジンの取り込み (v0.1.92 スナップショット)

本家 Strata `v0.2.40` のエンジン (`0.1.92`, commit `715c2c3b1d19d4b87b1a930e20a3286d25765d11`) を
[upstream-engine-v0.1.91](../upstream-engine-v0.1.91/) に別系統で隔離取り込みしました (2026-12-23 fetch)。
ディレクトリ名は取り込み作業開始時点の版名で、中身は `engine/CMakeLists.txt` の `0.1.92` です。
出典とライセンスは同ディレクトリの [UPSTREAM.md](../upstream-engine-v0.1.91/UPSTREAM.md) を参照してください。

このスナップショットは**目的**: 本家 0.2.38 で追加された Meta **Muse-Glimmer 1.5 30B** サポート
(`engine/src/glimmer/`、Cleanroom CUDA/HIP/Metal/SYCL エンジン) を、既存の Gemma 4 サービス
(`build-local-p2200/`、`gemma4-server.sh`) に一切触れずに P2200 (sm_61) でビルド・検証することです。
Pascal 向けには本家エンジンに sm_61 DP4A パスと planner クラスが既に入っています。

## 確認済みのこと (2026-12-23、probe ビルド)

- `src/glimmer` は自己完結型で、外部依存は `include/strata/quant/strata-quant-common.h` と
  `third_party/stb` のみ (両方このフォークに存在)。
- CUDA 12.2 + **gcc-12** (nvcc 12.2 の host 上限) + `-DCMAKE_CUDA_ARCHITECTURES=61` で
  ビルド成功 (`-DSTRATA_BUILD_GLIMMER=ON`、既存の `build-local-p2200/` 設定に追加)。
  `strata-glimmer --version` → `0.1.69 (muse-glimmer)` (ルート CMake の版を継承)。
- 非 AVX2 CPU 向けに base TU は `-msse4.2 -mno-avx2`、AVX2/AVX-512 TU は別ファイルで
  ランタイム CPU selector が使い分ける設計。

### P2200 実機での推論確認 (2026-12-23)

モデル: `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf` (10.2 GiB、ISTA-DASLab) +
DFlash-2 drafter (未使用、`--draft`  なし) を ~/models/ に取得。

| 項目 | 結果 |
| --- | --- |
| 起動 | OK。hybrid CPU+GPU FFN (34/52 レベル split、RAM 4.0 GiB、CPU workers 3)、VRAM 3.96 GiB、KV q4_1(global)+fp16(SWA)、ctx 131072 |
| 生成 (`--serve-stdio`、3 token 入力 → 16 token) | 完了。prefill 26.3 s、decode 合計 88 s (**0.17 tok/s**) |
| 判定 | **動くが実用速度ではない**。5 GB VRAM + 16 GB RAM + PCIe Gen1 の構成では 30B dense の hybrid 実行は遅く、Gemma 4 26B-A4B MoE (約 8-12 tok/s) とは桁が違う。DFlash-2 drafter やより小さい量子化でも体感改善は限定的と推定 |

`--serve` (line protocol) の `PREFILL` は pos0>0 を空キャッシュに要求すると
"gap exceeds initialized KV extent" で拒否される (仕様どおり。stdio JSON 経路は正常)。
`glimmer_unit_tests` の `test_vision_cuda_parity` は VRAM 5 GB では weight cache
条件を満たせず fail (環境依存、推論本体とは無関係)。

**結論: P2200 では Muse Glimmer 1.5 は「動くが実用的でない」。
さらに 2026-12-24 に公司の RTX 3070 (8 GB) でも試したが実用にならず、
日常利用は Gemma 4 のまま。** エンジンは OPT-IN のまま同梱し、必要になってから
使う形にする。

### DFlash-2 drafter での再検証 (2026-12-24、P2200)

会社で Q4 + llama.cpp が 6 t/s だった件について、このマシンで
`--draft dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` (drafter 1.75 GB) と
`--suffix 0` (n-gram drafter 無効) の組み合わせを同じ 3 token → 16 token
ベンチで再実行:

| 構成 | prefill | decode | 結果 |
| --- | --- | --- | --- |
| drafter なし (2026-12-23) | 16.0 s | 85.9 s (0.17 tok/s) | 完了 |
| DFlash-2 + suffix 無効 | — | — | **10 分以上かかって 16 token 完走せず** |

drafter は「引用・反復」のある出力でしか当たらない上、外したときの検証コストが
このマシン (CPU FFN 49/52 レベル、i5-3470) では痛く、**むしろ遅くなる**ことを確認。
drafter なしの 0.17 tok/s がこの環境での最速。結論は変わらない: **Gemma 4 のまま**。

会社 3070 で再挑戦する場合は [GLIMMER_ON_RTX3070.ja.md](GLIMMER_ON_RTX3070.ja.md)
(sm_86 ビルド手順。drafter は閾値を上げてから試すこと)。

## 現在の状態 (2026-12-23)

- `src/glimmer` (Meta Muse-Glimmer 1.5 30B、本家 0.2.38 追加の Cleanroom エンジン) を
  フォークのルートツリーに取り込み、`-DSTRATA_BUILD_GLIMMER=ON` の OPT-IN ターゲット
  `strata-glimmer` として構築・実機確認済み (P2200、CUDA 12.2 + gcc-12 + sm_61)。
  詳細: [UPSTREAM_ENGINE_v0.1.92.ja.md](UPSTREAM_ENGINE_v0.1.92.ja.md)。
- ルートエンジン本体 (`strata`, `strata-gemma4`) の v0.1.92 への更新は未着手。
  計画は [ENGINE_MERGE_PLAN_0.1.92.ja.md](ENGINE_MERGE_PLAN_0.1.92.ja.md)。
  Glimmer が実用レベルで動かないことが判明したため (上記)、ルートエンジンの
  フルマージも当面見送り。