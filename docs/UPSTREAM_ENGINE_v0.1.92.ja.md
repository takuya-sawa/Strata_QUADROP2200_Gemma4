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
  standalone ビルド成功。`strata-glimmer --version` → `0.1.90 (muse-glimmer)`。
- 非 AVX2 CPU 向けに base TU は `-msse4.2 -mno-avx2`、AVX2/AVX-512 TU は別ファイルで
  ランタイム CPU selector が使い分ける設計。
- 既知の制約: `glimmer_unit_tests` の `test_vision_cuda_parity` は VRAM 5 GB では
  weight cache 条件を満たせず fail (環境依存、推論本体とは無関係)。

## 今後の統合方針

1. `strata-glimmer` ターゲットをフォークのルート CMake にOption付きで追加 (既存ターゲット不変)。
2. Muse-Glimmer 1.5 GGUF を ~/models/ に取得し、P2200 + 16 GB RAM の hybrid CPU/GPU 構成で実測。
3. エンジン全体 (0.1.69 → 0.1.92、約 4,100 コミット) のルートツリーへの統合は別段階で検討。